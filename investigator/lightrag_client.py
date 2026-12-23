"""Configure and manage the local LightRAG client lifecycle."""

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer

from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME
from investigator.graph_schema import build_extraction_guidance
from investigator.lightrag_embeddings import embed_for_lightrag
from investigator.lightrag_llm import generate_for_lightrag
from investigator.llm_client import MAX_OUTPUT_TOKENS, OPENROUTER_URL


GRAPH_DIR = Path("data/graph")
logger = logging.getLogger(__name__)


def create_client(
    *,
    model: str,
    extraction_output_tokens: int,
    keyword_output_tokens: int,
    working_dir: Path | str = GRAPH_DIR,
    tokenizer: Tokenizer | None = None,
    chunking_func: Callable[..., object] | None = None,
    max_concurrency: int = 1,
    enable_llm_cache: bool = True,
) -> LightRAG:
    """Create a LightRAG instance with the approved local model and storages."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must not be empty")
    if type(enable_llm_cache) is not bool:
        raise ValueError("enable_llm_cache must be a boolean")
    for name, limit in (
        ("extraction_output_tokens", extraction_output_tokens),
        ("keyword_output_tokens", keyword_output_tokens),
        ("max_concurrency", max_concurrency),
    ):
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"{name} must be a positive integer")

    directory = Path(working_dir).resolve()
    logger.info(
        "Configuring LightRAG: directory=%s model=%s extraction_max_tokens=%d "
        "keyword_max_tokens=%d max_concurrency=%d enable_llm_cache=%s",
        directory, model, extraction_output_tokens, keyword_output_tokens,
        max_concurrency, enable_llm_cache,
    )
    role_limits = {
        "extract": extraction_output_tokens,
        "keyword": keyword_output_tokens,
        "query": MAX_OUTPUT_TOKENS,
        "vlm": MAX_OUTPUT_TOKENS,
    }
    chunking_options = {"chunking_func": chunking_func} if chunking_func is not None else {}
    return LightRAG(
        working_dir=str(directory),
        workspace="",
        kv_storage="JsonKVStorage",
        config_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="FaissVectorDBStorage",
        addon_params={"entity_types_guidance": build_extraction_guidance()},
        tokenizer=tokenizer,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIMENSIONS,
            model_name=MODEL_NAME,
            supports_asymmetric=True,
            func=embed_for_lightrag,
        ),
        embedding_batch_num=10,
        embedding_func_max_async=1,
        llm_model_func=generate_for_lightrag,
        llm_model_name=model,
        llm_model_kwargs={"model": model, "output_token_limit": MAX_OUTPUT_TOKENS},
        role_llm_configs={
            role: {
                "kwargs": {"model": model, "output_token_limit": limit},
                "max_async": max_concurrency,
                "metadata": {"binding": "openrouter", "model": model, "host": OPENROUTER_URL},
            }
            for role, limit in role_limits.items()
        },
        llm_model_max_async=max_concurrency,
        max_parallel_insert=max_concurrency,
        entity_extract_max_gleaning=1,
        enable_llm_cache=enable_llm_cache,
        enable_llm_cache_for_entity_extract=enable_llm_cache,
        **chunking_options,
    )


@asynccontextmanager
async def open_client(client: LightRAG) -> AsyncIterator[LightRAG]:
    """Initialize and finalize the client's storages on the same event loop."""
    start = time.monotonic()
    logger.info("Initializing LightRAG: directory=%s", client.working_dir)
    try:
        try:
            await client.initialize_storages()
        except Exception:
            logger.exception("LightRAG initialization failed: directory=%s", client.working_dir)
            raise
        logger.info(
            "LightRAG initialized: directory=%s elapsed=%.2fs",
            client.working_dir, time.monotonic() - start,
        )
        yield client
    finally:
        close_start = time.monotonic()
        try:
            await client.finalize_storages()
        except Exception:
            logger.exception("LightRAG finalization failed: directory=%s", client.working_dir)
            raise
        logger.info(
            "LightRAG finalized: directory=%s elapsed=%.2fs",
            client.working_dir, time.monotonic() - close_start,
        )
