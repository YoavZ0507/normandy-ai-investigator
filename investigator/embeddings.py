"""Generate text embeddings using the local Ollama service."""

import json
import logging
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL_NAME = "embeddinggemma-2:270m"
EMBEDDING_DIMENSIONS = 768
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
REQUEST_TIMEOUT_SECONDS = 60
logger = logging.getLogger(__name__)


def embed_passages(passages: list[dict[str, str]]) -> list[list[float]]:
    """Embed passages in their original order using the document prefix."""
    if not passages:
        return []

    texts = [
        f"title: {passage['title']} | text: {passage['text']}"
        for passage in passages
    ]
    return _request_embeddings(texts)


def embed_query(question: str) -> list[float]:
    """Embed a nonempty question using the question-answering task prefix."""
    if not question.strip():
        raise ValueError("question must not be empty")

    text = f"task: question answering | query: {question.strip()}"
    return _request_embeddings([text])[0]


def _request_embeddings(texts: list[str]) -> list[list[float]]:
    """Return one validated embedding per input text, in input order."""
    if not texts:
        return []

    body = {
        "model": MODEL_NAME,
        "input": texts,
        "truncate": False,
    }
    request = Request(
        OLLAMA_EMBED_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.monotonic()
    logger.info("Ollama embedding request: model=%s inputs=%d", MODEL_NAME, len(texts))

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except HTTPError as exc:
        logger.error("Ollama embedding request failed: HTTP %d", exc.code)
        raise RuntimeError(f"Ollama embedding request failed: HTTP {exc.code}") from exc
    except (URLError, OSError) as exc:
        logger.error("Ollama embedding request failed: %s", type(exc).__name__)
        raise RuntimeError("Could not connect to the local Ollama service") from exc
    except (ValueError, UnicodeError) as exc:
        logger.error("Ollama returned an invalid JSON response")
        raise RuntimeError("Ollama returned an invalid JSON response") from exc

    vectors = payload.get("embeddings") if isinstance(payload, dict) else None
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        logger.error("Ollama returned an unexpected number of embeddings")
        raise RuntimeError("Ollama returned an unexpected number of embeddings")

    for index, vector in enumerate(vectors):
        if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
            logger.error("Ollama embedding %d has invalid dimensions", index)
            raise RuntimeError(f"Ollama embedding {index} has invalid dimensions")
        if not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in vector
        ):
            logger.error("Ollama embedding %d contains an invalid numeric value", index)
            raise RuntimeError(f"Ollama embedding {index} contains an invalid numeric value")

    logger.info(
        "Ollama embedding request completed: model=%s inputs=%d dimensions=%d elapsed=%.2fs",
        MODEL_NAME,
        len(texts),
        EMBEDDING_DIMENSIONS,
        time.monotonic() - start,
    )
    return [[float(value) for value in vector] for vector in vectors]
