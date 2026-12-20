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
    logger.info("OpenRouter generation request: model=%s", model)
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except HTTPError as exc:
        logger.error("OpenRouter generation failed: HTTP %d", exc.code)
        raise RuntimeError(f"OpenRouter generation failed: HTTP {exc.code}") from None
    except (URLError, OSError) as exc:
        logger.error("OpenRouter generation failed: %s", type(exc).__name__)
        raise RuntimeError("Could not complete the OpenRouter request") from None
    except (ValueError, UnicodeError):
        logger.error("OpenRouter returned an invalid JSON response")
        raise RuntimeError("OpenRouter returned an invalid JSON response") from None

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        logger.error("OpenRouter returned an unexpected response structure")
        raise RuntimeError("OpenRouter returned an unexpected response structure") from None
    if not isinstance(content, str) or not content.strip():
        logger.error("OpenRouter returned no generated text")
        raise RuntimeError("OpenRouter returned no generated text")

    logger.info(
        "OpenRouter generation completed: model=%s elapsed=%.2fs",
        model,
        time.monotonic() - start,
    )
    return content
