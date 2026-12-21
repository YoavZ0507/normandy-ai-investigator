"""Send prepared prompts to OpenRouter and return generated text."""

import json
import logging
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 60
MAX_OUTPUT_TOKENS = 512
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
logger = logging.getLogger(__name__)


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


def generate(prompt: str, model: str) -> str:
    """Send one bounded chat-completions request and return its text."""
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if not model.strip():
        raise ValueError("model must not be empty")

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_OUTPUT_TOKENS,
        "reasoning": {"enabled": False},
    }
    request = Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    start = time.monotonic()
    logger.info(
        "OpenRouter generation request: model=%s prompt_chars=%d max_tokens=%d timeout=%ds reasoning_enabled=false",
        model, len(prompt), MAX_OUTPUT_TOKENS, REQUEST_TIMEOUT_SECONDS,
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
        completion_details = usage.get("completion_tokens_details")
        reasoning_tokens = completion_details.get("reasoning_tokens") if isinstance(completion_details, dict) else None
        logger.info(
            "OpenRouter usage: input_tokens=%s output_tokens=%s total_tokens=%s reasoning_tokens=%s cost_credits=%s",
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
            usage.get("total_tokens"), reasoning_tokens, usage.get("cost"),
        )

    if choice.get("finish_reason") == "length":
        logger.warning("OpenRouter reached the configured output-token limit: max_tokens=%d", MAX_OUTPUT_TOKENS)

    if not isinstance(content, str) or not content.strip():
        logger.error("OpenRouter returned no generated text: elapsed=%.2fs", time.monotonic() - start)
        raise RuntimeError("OpenRouter returned no generated text")

    logger.info(
        "OpenRouter generation completed: model=%s elapsed=%.2fs",
        model,
        time.monotonic() - start,
    )
    return content
