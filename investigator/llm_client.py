"""Send prepared prompts to OpenRouter and return generated text."""

import json
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 60
MAX_OUTPUT_TOKENS = 512
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
logger = logging.getLogger(__name__)


@dataclass
class RequestUsage:
    """Measure and bound OpenRouter requests within one experiment."""

    max_calls: int
    requests_per_minute: int | None = None
    calls: int = 0
    usage_reports: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_reports: int = 0
    cost: float = 0.0
    succeeded: int = 0
    failed: int = 0
    provider_calls: dict[str, int] = field(default_factory=dict)
    provider_latencies: dict[str, list[float]] = field(default_factory=dict)
    provider_costs: dict[str, float] = field(default_factory=dict)
    finish_reasons: dict[str, int] = field(default_factory=dict)
    error_reasons: dict[str, int] = field(default_factory=dict)
    latencies: list[float] = field(default_factory=list)
    input_token_counts: list[int] = field(default_factory=list)
    output_token_counts: list[int] = field(default_factory=list)
    call_records: list[dict[str, object]] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False)
    _pace_lock: Lock = field(default_factory=Lock, repr=False)
    _next_call_at: float | None = field(default=None, init=False, repr=False)

    def reserve_call(self) -> None:
        with self._pace_lock:
            with self._lock:
                if self.calls >= self.max_calls:
                    raise RuntimeError(f"OpenRouter request limit reached ({self.max_calls})")
            if self.requests_per_minute is not None:
                if self._next_call_at is not None:
                    delay = self._next_call_at - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                self._next_call_at = time.monotonic() + 60 / self.requests_per_minute
            with self._lock:
                self.calls += 1

    def record_usage(self, usage: dict, *, provider: str | None = None) -> None:
        with self._lock:
            counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens"))
            if all(type(count) is int and count >= 0 for count in counts):
                self.input_tokens += counts[0]
                self.output_tokens += counts[1]
                self.total_tokens += counts[2]
                self.input_token_counts.append(counts[0])
                self.output_token_counts.append(counts[1])
                self.usage_reports += 1
            cost = usage.get("cost")
            if type(cost) in (int, float) and cost >= 0:
                self.cost += cost
                self.cost_reports += 1
                if provider:
                    self.provider_costs[provider] = self.provider_costs.get(provider, 0.0) + float(cost)

    def record_response(
        self,
        *,
        provider: str | None,
        finish_reason: str | None,
        elapsed: float,
        ok: bool,
        error: str | None = None,
        model: str | None = None,
        generation_id: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        cost: float | None = None,
        prompt_chars: int | None = None,
        response_chars: int | None = None,
    ) -> None:
        with self._lock:
            self.latencies.append(elapsed)
            provider_name = provider if isinstance(provider, str) and provider.strip() else "unknown"
            self.provider_calls[provider_name] = self.provider_calls.get(provider_name, 0) + 1
            self.provider_latencies.setdefault(provider_name, []).append(elapsed)
            reason_name = finish_reason if isinstance(finish_reason, str) and finish_reason.strip() else "unknown"
            self.finish_reasons[reason_name] = self.finish_reasons.get(reason_name, 0) + 1
            if ok:
                self.succeeded += 1
            else:
                self.failed += 1
                if error:
                    self.error_reasons[error] = self.error_reasons.get(error, 0) + 1
            self.call_records.append({
                "model": model,
                "provider": provider_name,
                "generation_id": generation_id,
                "finish_reason": reason_name,
                "elapsed": elapsed,
                "ok": ok,
                "error": error,
                "input_tokens": input_tokens if type(input_tokens) is int and input_tokens >= 0 else None,
                "output_tokens": output_tokens if type(output_tokens) is int and output_tokens >= 0 else None,
                "total_tokens": total_tokens if type(total_tokens) is int and total_tokens >= 0 else None,
                "cost": float(cost) if type(cost) in (int, float) and cost >= 0 else None,
                "prompt_chars": prompt_chars,
                "response_chars": response_chars,
            })

    def record_failure(
        self,
        reason: str,
        elapsed: float,
        *,
        model: str | None = None,
        prompt_chars: int | None = None,
    ) -> None:
        with self._lock:
            self.failed += 1
            self.latencies.append(elapsed)
            self.error_reasons[reason] = self.error_reasons.get(reason, 0) + 1
            self.call_records.append({
                "model": model,
                "provider": "unknown",
                "generation_id": None,
                "finish_reason": "error",
                "elapsed": elapsed,
                "ok": False,
                "error": reason,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "cost": None,
                "prompt_chars": prompt_chars,
                "response_chars": None,
            })

    def record_count(self) -> int:
        with self._lock:
            return len(self.call_records)

    def records_since(self, index: int) -> list[dict[str, object]]:
        with self._lock:
            return [dict(record) for record in self.call_records[index:]]


_request_usage: ContextVar[RequestUsage | None] = ContextVar("openrouter_request_usage", default=None)


@contextmanager
def track_requests(max_calls: int, *, requests_per_minute: int | None = None) -> Iterator[RequestUsage]:
    """Collect usage and limit calls in the current experiment, including worker threads."""
    if type(max_calls) is not int or max_calls <= 0:
        raise ValueError("max_calls must be a positive integer")
    if requests_per_minute is not None and (
        type(requests_per_minute) is not int or requests_per_minute <= 0
    ):
        raise ValueError("requests_per_minute must be a positive integer")
    usage = RequestUsage(max_calls, requests_per_minute)
    token = _request_usage.set(usage)
    try:
        yield usage
    finally:
        _request_usage.reset(token)


def _api_key() -> str:
    """Load the API key from the environment or the local configuration."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key and ENV_FILE.is_file():
        for line in ENV_FILE.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("Check OPENROUTER_API_KEY")
    return key


def generate(
    prompt: str,
    model: str,
    *,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    response_format: dict[str, str] | None = None,
    reject_truncated: bool = False,
) -> str:
    """Send one bounded chat-completions request and return its text."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must not be empty")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must not be empty")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise ValueError("system_prompt must be a string")
    if history_messages is not None and not isinstance(history_messages, list):
        raise ValueError("history_messages must be a list")
    if response_format is not None and response_format not in (
        {"type": "text"}, {"type": "json_object"}
    ):
        raise ValueError("response_format must request text or a JSON object")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for message in history_messages or []:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in ("system", "user", "assistant")
            or not isinstance(message["content"], str)
        ):
            raise ValueError("history_messages must contain valid text chat messages")
        messages.append(message)
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False},
    }
    if response_format is not None:
        body["response_format"] = response_format
    request = Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    request_usage = _request_usage.get()
    if request_usage is not None:
        request_usage.reserve_call()
    start = time.monotonic()
    logger.info(
        "OpenRouter generation request: model=%s prompt_chars=%d messages=%d max_tokens=%d timeout=%ds reasoning_enabled=false",
        model, len(prompt), len(messages), max_tokens, REQUEST_TIMEOUT_SECONDS,
    )
    status = None
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status = getattr(response, "status", None)
            payload = json.load(response)
    except HTTPError as exc:
        elapsed = time.monotonic() - start
        if request_usage is not None:
            request_usage.record_failure(f"HTTP {exc.code}", elapsed, model=model, prompt_chars=len(prompt))
        logger.error("OpenRouter generation failed: HTTP %d elapsed=%.2fs", exc.code, elapsed)
        raise RuntimeError(f"OpenRouter generation failed: HTTP {exc.code}") from None
    except (URLError, OSError) as exc:
        elapsed = time.monotonic() - start
        if request_usage is not None:
            request_usage.record_failure(type(exc).__name__, elapsed, model=model, prompt_chars=len(prompt))
        logger.error("OpenRouter generation failed: %s elapsed=%.2fs", type(exc).__name__, elapsed)
        raise RuntimeError("Could not complete the OpenRouter request") from None
    except (ValueError, UnicodeError):
        elapsed = time.monotonic() - start
        if request_usage is not None:
            request_usage.record_failure("invalid_json", elapsed, model=model, prompt_chars=len(prompt))
        logger.error("OpenRouter returned an invalid JSON response: status=%s elapsed=%.2fs", status, elapsed)
        raise RuntimeError("OpenRouter returned an invalid JSON response") from None

    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        elapsed = time.monotonic() - start
        if request_usage is not None:
            request_usage.record_failure("unexpected_structure", elapsed, model=model, prompt_chars=len(prompt))
        logger.error("OpenRouter returned an unexpected response structure: status=%s elapsed=%.2fs", status, elapsed)
        raise RuntimeError("OpenRouter returned an unexpected response structure") from None

    elapsed = time.monotonic() - start
    provider = payload.get("provider")
    finish_reason = choice.get("finish_reason")
    served_model = payload.get("model") if isinstance(payload.get("model"), str) else model
    generation_id = payload.get("id") if isinstance(payload.get("id"), str) else None
    response_chars = len(content) if isinstance(content, str) else None
    logger.info(
        "OpenRouter response: status=%s generation_id=%s served_model=%s provider=%s finish_reason=%s response_chars=%s elapsed=%.2fs",
        status, generation_id, served_model, provider,
        finish_reason, response_chars,
        elapsed,
    )
    usage = payload.get("usage")
    in_tok = out_tok = tot_tok = None
    call_cost = None
    if isinstance(usage, dict):
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")
        tot_tok = usage.get("total_tokens")
        call_cost = usage.get("cost")
        if request_usage is not None:
            request_usage.record_usage(usage, provider=provider if isinstance(provider, str) else None)
        completion_details = usage.get("completion_tokens_details")
        reasoning_tokens = completion_details.get("reasoning_tokens") if isinstance(completion_details, dict) else None
        logger.info(
            "OpenRouter usage: input_tokens=%s output_tokens=%s total_tokens=%s reasoning_tokens=%s cost_credits=%s",
            in_tok, out_tok, tot_tok, reasoning_tokens, call_cost,
        )

    call_meta = {
        "model": served_model,
        "generation_id": generation_id,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "cost": call_cost,
        "prompt_chars": len(prompt),
        "response_chars": response_chars,
    }

    if finish_reason == "error":
        if request_usage is not None:
            request_usage.record_response(
                provider=provider, finish_reason=finish_reason, elapsed=elapsed,
                ok=False, error="provider_error", **call_meta,
            )
        logger.error("OpenRouter provider reported an error finish_reason: provider=%s", provider)
        raise RuntimeError("OpenRouter provider returned an error finish_reason")

    if finish_reason == "length":
        logger.warning("OpenRouter reached the configured output-token limit: max_tokens=%d", max_tokens)
        if reject_truncated:
            if request_usage is not None:
                request_usage.record_response(
                    provider=provider, finish_reason=finish_reason, elapsed=elapsed,
                    ok=False, error="truncated", **call_meta,
                )
            raise RuntimeError("OpenRouter response was truncated by the output-token limit")

    if not isinstance(content, str) or not content.strip():
        if request_usage is not None:
            request_usage.record_response(
                provider=provider, finish_reason=finish_reason, elapsed=elapsed,
                ok=False, error="empty_text", **call_meta,
            )
        logger.error("OpenRouter returned no generated text: elapsed=%.2fs", elapsed)
        raise RuntimeError("OpenRouter returned no generated text")

    if request_usage is not None:
        request_usage.record_response(
            provider=provider, finish_reason=finish_reason, elapsed=elapsed, ok=True, **call_meta,
        )
    logger.info(
        "OpenRouter generation completed: model=%s elapsed=%.2fs",
        model,
        elapsed,
    )
    return content
