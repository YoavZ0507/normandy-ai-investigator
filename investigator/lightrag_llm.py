"""Adapt LightRAG's asynchronous model interface to the OpenRouter client."""

import asyncio

from investigator.llm_client import generate


async def generate_for_lightrag(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
    *,
    model: str,
    output_token_limit: int,
    max_tokens: int | None = None,
    response_format: dict[str, str] | None = None,
    stream: bool | None = None,
    hashing_kv: object | None = None,
) -> str:
    """Return a complete response within the configured LightRAG role's limit.

    LightRAG supplies hashing_kv for its own caching. The transport needs only
    the chat messages and request settings. Streaming is outside this interface.
    """
    if type(output_token_limit) is not int or output_token_limit <= 0:
        raise ValueError("output_token_limit must be a positive integer")
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
        raise ValueError("max_tokens must be a positive integer")
    if stream:
        raise ValueError("Streaming is not supported by the LightRAG adapter")

    effective_limit = output_token_limit
    if max_tokens is not None:
        effective_limit = min(max_tokens, output_token_limit)

    return await asyncio.to_thread(
        generate,
        prompt,
        model,
        system_prompt=system_prompt,
        history_messages=history_messages,
        max_tokens=effective_limit,
        response_format=response_format,
        reject_truncated=True,
    )
