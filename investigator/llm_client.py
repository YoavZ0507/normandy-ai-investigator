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

    def record_usage(self, usage: dict) -> None:
        with self._lock:
            counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens"))
            if all(type(count) is int and count >= 0 for count in counts):
                self.input_tokens += counts[0]
                self.output_tokens += counts[1]
                self.total_tokens += counts[2]
                self.usage_reports += 1
            cost = usage.get("cost")
            if type(cost) in (int, float) and cost >= 0:
                self.cost += cost
                self.cost_reports += 1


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
        logger.error("OpenRouter generation failed: HTTP %d elapsed=%.2fs", exc.code, time.monotonic() - start)
        raise RuntimeError(f"OpenRouter generation failed: HTTP {exc.code}") from None
    except (URLError, OSError) as exc:
        logger.error("OpenRouter generation failed: %s elapsed=%.2fs", type(exc).__name__, time.monotonic() - start)
        raise RuntimeError("Could not complete the OpenRouter request") from None
    except (ValueError, UnicodeError):
        logger.error("OpenRouter returned an invalid JSON response: status=%s elapsed=%.2fs", status, time.monotonic() - start)
        raise RuntimeError("OpenRouter returned an invalid JSON response") from None

    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        logger.error("OpenRouter returned an unexpected response structure: status=%s elapsed=%.2fs", status, time.monotonic() - start)
        raise RuntimeError("OpenRouter returned an unexpected response structure") from None

    logger.info(
        "OpenRouter response: status=%s generation_id=%s served_model=%s provider=%s finish_reason=%s response_chars=%s elapsed=%.2fs",
        status, payload.get("id"), payload.get("model"), payload.get("provider"),
        choice.get("finish_reason"), len(content) if isinstance(content, str) else None,
        time.monotonic() - start,
    )
    usage = payload.get("usage")
    if isinstance(usage, dict):
        if request_usage is not None:
            request_usage.record_usage(usage)
        completion_details = usage.get("completion_tokens_details")
        reasoning_tokens = completion_details.get("reasoning_tokens") if isinstance(completion_details, dict) else None
        logger.info(
            "OpenRouter usage: input_tokens=%s output_tokens=%s total_tokens=%s reasoning_tokens=%s cost_credits=%s",
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
            usage.get("total_tokens"), reasoning_tokens, usage.get("cost"),
        )

    if choice.get("finish_reason") == "length":
        logger.warning("OpenRouter reached the configured output-token limit: max_tokens=%d", max_tokens)
        if reject_truncated:
            raise RuntimeError("OpenRouter response was truncated by the output-token limit")

    if not isinstance(content, str) or not content.strip():
        logger.error("OpenRouter returned no generated text: elapsed=%.2fs", time.monotonic() - start)
        raise RuntimeError("OpenRouter returned no generated text")

    logger.info(
        "OpenRouter generation completed: model=%s elapsed=%.2fs",
        model,
        time.monotonic() - start,
    )
    return content
