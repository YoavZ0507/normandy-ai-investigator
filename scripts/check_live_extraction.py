"""Run the three-passage extraction pilot against the selected free model.

Run from the repository with: .venv/bin/python -m scripts.check_live_extraction
"""

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from lightrag.constants import GRAPH_FIELD_SEP

from investigator.graph_indexing import build_or_load_graph
from investigator.indexing import load_saved_passages
from investigator.lightrag_client import create_client, open_client
from investigator.llm_client import track_requests


DATA = Path(__file__).resolve().parents[1] / "data"
MODEL = "nvidia/nemotron-3.5-super-vl:free"
PASSAGE_IDS = (
    "doc_05a0e6031d15_p004",
    "doc_1352fe61c6f6_p026",
    "doc_bd9131230a06_p002",
)
logger = logging.getLogger(__name__)


async def run_pilot(
    workspace: Path, extraction_output_tokens: int, model: str | None = None
) -> None:
    """Build or reload only the selected passages and print inspectable graph evidence."""
    if workspace.resolve().is_relative_to((DATA / "graph").resolve()):
        raise ValueError("The pilot must use a separate graph workspace")

    selected_model = MODEL if model is None else model
    if not isinstance(selected_model, str) or not selected_model.strip():
        raise ValueError("model must not be empty")

    saved = {passage["passage_id"]: passage for passage in load_saved_passages(DATA / "passages.json")}
    missing = set(PASSAGE_IDS) - saved.keys()
    if missing:
        raise ValueError(f"Missing pilot passages: {', '.join(sorted(missing))}")
    selected = [saved[passage_id] for passage_id in PASSAGE_IDS]
    options = {
        "model": selected_model,
        "extraction_output_tokens": extraction_output_tokens,
        "keyword_output_tokens": 512,
        "working_dir": workspace,
    }

    print(f"Model: {selected_model}", flush=True)
    print(f"Pilot workspace: {workspace}", flush=True)
    print(f"Selected passages: {', '.join(PASSAGE_IDS)}", flush=True)
    with TemporaryDirectory() as directory:
        sample_path = Path(directory) / "passages.json"
        sample_path.write_text(json.dumps({"passages": selected}, ensure_ascii=False), encoding="utf-8")
        action, mapping = await build_or_load_graph(
            passages_path=sample_path, documents_dir=DATA / "documents", **options,
        )

    async with open_client(create_client(**options)) as client:
        graph = client.chunk_entity_relation_graph
        nodes = await graph.get_all_nodes()
        edges = await graph.get_all_edges()

    print(f"\nGraph action: {action.upper()}")
    print(f"\nENTITIES ({len(nodes)})")
    for node in sorted(nodes, key=lambda item: item["id"]):
        source_ids = node.get("source_id", "").split(GRAPH_FIELD_SEP)
        sources = [mapping.get(source_id, f"UNRESOLVED: {source_id}") for source_id in source_ids]
        print(f"- {node['id']} [{node.get('entity_type', 'unknown').upper()}]")
        print(f"  {node.get('description', '')}")
        print(f"  Passages: {', '.join(sources)}")

    print(f"\nRELATIONSHIPS ({len(edges)})")
    for edge in sorted(edges, key=lambda item: (item["source"], item["target"])):
        source_ids = edge.get("source_id", "").split(GRAPH_FIELD_SEP)
        sources = [mapping.get(source_id, f"UNRESOLVED: {source_id}") for source_id in source_ids]
        print(f"- {edge['source']} — {edge['target']} [{edge.get('keywords', '')}]")
        print(f"  {edge.get('description', '')}")
        print(f"  Passages: {', '.join(sources)}")

    print("\nSOURCE PASSAGES")
    for passage in selected:
        print(f"{passage['passage_id']} — {passage['title']}")
        print(passage["source_url"])
        print(f"{passage['text']}\n")

    unresolved = {
        source_id for record in nodes + edges
        for source_id in record.get("source_id", "").split(GRAPH_FIELD_SEP)
        if source_id not in mapping
    }
    if unresolved:
        raise RuntimeError(f"Unresolved graph sources: {', '.join(sorted(unresolved))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None)
    parser.add_argument("--workspace", type=Path, default=DATA / "graph_pilot")
    parser.add_argument("--max-calls", type=int, default=8)
    parser.add_argument("--extraction-output-tokens", type=int, default=2048)
    args = parser.parse_args(argv)
    if args.model is not None and not args.model.strip():
        parser.error("--model must not be empty")
    if args.max_calls <= 0 or args.extraction_output_tokens <= 0:
        parser.error("Call and output-token limits must be positive")

    start = time.monotonic()
    with track_requests(args.max_calls) as usage:
        status = 0
        try:
            asyncio.run(run_pilot(args.workspace, args.extraction_output_tokens, model=args.model))
        except Exception as exc:
            logger.error("Extraction pilot failed: %s", exc)
            status = 1

    print("\n=== PILOT SUMMARY ===")
    print(f"Status: {'FAILED' if status else 'READY FOR REVIEW'}")
    print(f"OpenRouter calls: {usage.calls}/{usage.max_calls}")
    print(f"Reported input/output/total tokens: {usage.input_tokens}/{usage.output_tokens}/{usage.total_tokens}")
    print(f"Token usage reports: {usage.usage_reports}/{usage.calls}")
    print(f"Reported cost: {usage.cost:.8f} credits ({usage.cost_reports}/{usage.calls} calls reported cost)")
    print(f"Elapsed: {time.monotonic() - start:.2f}s")
    return status


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
