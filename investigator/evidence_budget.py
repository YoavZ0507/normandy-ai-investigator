"""Shared tokenizer loading and evidence-token counting for Ordinary RAG and GraphRAG."""

from dataclasses import dataclass, field
from functools import lru_cache
import logging
from pathlib import Path
import time
from typing import Any

from tokenizers import Tokenizer


EVIDENCE_TOKEN_LIMIT = 2000
TOKENIZER_NAME = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
TOKENIZER_REVISION = "fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe"
DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "tokenizers"
    / "nemotron-3.5-super-vl"
    / "tokenizer.json"
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceTokenizer:
    """Compiled local tokenizer and metadata used for shared evidence accounting."""

    name: str
    revision: str
    is_estimate: bool
    path: Path
    _compiled: Any = field(repr=False, compare=False)

    def count_tokens(self, text: str) -> int:
        """Return exact token count for serialized evidence text without special tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return 0
        return len(self._compiled.encode(text, add_special_tokens=False).ids)

    def display_name(self) -> str:
        """Return the tokenizer label shown to users, marking estimates explicitly."""
        return f"{self.name} (estimate)" if self.is_estimate else self.name


@lru_cache(maxsize=4)
def _compile_tokenizer_file(resolved_path: str) -> Any:
    """Load and compile a local Hugging Face tokenizer.json file."""
    loaded = Tokenizer.from_file(resolved_path)
    return loaded.compile() if hasattr(loaded, "compile") else loaded


def load_evidence_tokenizer(
    path: str | Path = DEFAULT_TOKENIZER_PATH,
    *,
    name: str = TOKENIZER_NAME,
    revision: str = TOKENIZER_REVISION,
    is_estimate: bool = False,
) -> EvidenceTokenizer:
    """Load the local shared evidence tokenizer without network access."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        logger.error("Evidence tokenizer file not found: path=%s", resolved)
        raise FileNotFoundError(f"Evidence tokenizer file not found: {resolved}")

    start = time.monotonic()
    try:
        compiled = _compile_tokenizer_file(str(resolved))
    except Exception as exc:
        logger.error("Failed to load evidence tokenizer: path=%s error=%s", resolved, exc)
        raise ValueError(f"Invalid evidence tokenizer file: {resolved}") from exc

    logger.info(
        "Loaded evidence tokenizer: name=%s revision=%s estimate=%s path=%s elapsed=%.2fs",
        name, revision, is_estimate, resolved, time.monotonic() - start,
    )
    return EvidenceTokenizer(
        name=name,
        revision=revision,
        is_estimate=is_estimate,
        path=resolved,
        _compiled=compiled,
    )


def count_evidence_tokens(text: str, tokenizer: EvidenceTokenizer | None = None) -> int:
    """Count tokens in serialized evidence using the shared evidence tokenizer."""
    active = tokenizer if tokenizer is not None else load_evidence_tokenizer()
    return active.count_tokens(text)
