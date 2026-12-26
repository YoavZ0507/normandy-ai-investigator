# Normandy AI Investigator

An evidence-grounded question-answering system that compares Ordinary Retrieval-Augmented Generation (RAG) with GraphRAG over a historical collection about the Normandy campaign of June–August 1944. The project focuses on commanders, military units, chains of command, and battlefield operations.

Built for Assignment 3, Exercise 1 of Advanced Systems Development Using AI.

## Project overview

Historical questions often require connecting facts from several documents, while sources may omit information or provide conflicting accounts. This Python command-line application lets users choose a retrieval method, ask questions, and inspect the original supporting passages and source URLs. It also measures when graph-based retrieval improves or weakens the quality of evidence.

The fixed collection contains **12 source documents, 110 passages, 1,435 graph entities, and 1,889 relationships**. Both methods use the same answering model and a 2,000-token evidence allowance.

## Architecture

```mermaid
flowchart TD
    A[12 source documents collected with Exa] --> B[Hybrid paragraph and word-based chunking]
    B --> C[Local embeddings and FAISS index]
    B --> D[LightRAG entity and relationship extraction]
    D --> E[Persisted knowledge graph and vector indexes]
    C --> F[Ordinary RAG retrieval]
    E --> G[Hybrid graph retrieval and source mapping]
    F --> H[Shared evidence budget: 2,000 tokens]
    G --> H
    H --> I[Shared LLM answering via OpenRouter]
    I --> J[Citation validation and CLI output]
    F -. Measured runs .-> K[Langfuse]
    G -. Measured runs .-> K
    I -. Measured runs .-> K
```

- **Ordinary RAG:** embeds the question locally, searches the FAISS index, and retrieves the most similar original passages.
- **GraphRAG:** uses LightRAG Hybrid retrieval to combine entity-based and relationship-based search. Graph relationships are mapped back to their supporting original passages.
- **Shared answering pipeline:** selects complete evidence within the same token budget, generates a structured answer, validates cited passage IDs, and displays exact source text and URLs. Missing or conflicting evidence is explicitly handled.
- **Persistence:** the document passages, vector index, graph, and tokenizer assets are reusable across program restarts.

## Technology stack

| Component | Technology |
| --- | --- |
| Application | Python 3.12 |
| Source collection | Exa |
| Local embeddings | Ollama `embeddinggemma-2:270m` (768 dimensions) |
| Vector search | FAISS |
| Knowledge graph | LightRAG, NetworkX, and FAISS |
| Graph extraction | OpenRouter `deepseek/deepseek-v3.2` |
| Answering and query keyword extraction | OpenRouter `nvidia/nemotron-3.5-super-vl:free` |
| Evidence token counting | NVIDIA Nemotron tokenizer, loaded locally |
| Observability and evaluation | Langfuse |
| Testing | Python `unittest` |

## Getting started

### 1. Install dependencies

Use Python 3.12 and install [Ollama](https://ollama.com/). From the repository root, create a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the local embedding service

In a separate terminal, start Ollama if it is not already running.

```bash
ollama serve
```

Download the embedding model if necessary.

```bash
ollama pull embeddinggemma-2:270m
ollama list
```

LightRAG also uses an internal tokenizer. Populate its local cache once for offline initialization if needed.

```bash
TIKTOKEN_CACHE_DIR="$HOME/.tiktoken_cache" python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
```

### 3. Configure credentials

Create a local `.env` file using the following variable names. Supply your own credentials and keep this file private.

```dotenv
OPENROUTER_API_KEY=
EXA_API_KEY=
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

OpenRouter is required for live answering. Exa is needed for source collection, and Langfuse credentials are required for dataset synchronization and measured comparison runs. Local unit tests and mocked integration tests use controlled dependencies.

## Running the application

The repository includes the fixed collection and persisted retrieval artifacts, so a full graph build is unnecessary for the existing dataset.

```bash
python -m investigator.querying
```

Select a retrieval method when prompted, or choose one directly from the command line.

```bash
python -m investigator.querying --method ordinary
python -m investigator.querying --method graph
```

Example development question

> Who commanded the US VII Corps during the capture of Cherbourg?

Each response displays the chosen method, model, token count, answer, exact supporting passages, passage IDs, and original source URLs. GraphRAG also displays retrieved graph evidence and relationship provenance. Enter `exit` to close the session.

To create or reload the ordinary vector index, run:

```bash
python -m investigator.indexing
```

To construct or reload the graph, run:

```bash
python -m scripts.build_graph
```

Building a new graph uses external extraction-model calls and may incur API charges. The saved graph can be reused without repeating extraction.

## Evaluation and findings

The formal experiment compared both methods on eight held-out questions across four categories: direct, multi-document, unclear or conflicting, and missing information. Each method used the same answering model, evidence allowance, and fixed collection with query and LLM-response caches disabled. All 16 runs were recorded in Langfuse and manually assessed for answer correctness and citation support.

| Metric | Ordinary RAG | GraphRAG |
| --- | ---: | ---: |
| Completed runs | 8/8 | 8/8 |
| Correct answers | 5/8 | 3/8 |
| Partly correct answers | 2/8 | 4/8 |
| Incorrect answers | 1/8 | 1/8 |
| Mean query time | 5.65 s | 11.76 s |
| Mean total model tokens per query | 1,852.5 | 2,939.5 |
| Index construction time | 7.11 s | 24.7 min |
| Index construction cost | $0.00 | $0.34 |
| Total measured query cost | $0.00 | $0.00 |

Ordinary RAG delivered higher full-answer accuracy and lower latency on this small collection. GraphRAG recovered a commander succession fact in a dense historical table that vector search missed. The experiment also exposed graph entity aliasing, overly broad relationships, and multi-hop retrieval limitations. An answer can be factually correct even when its citations fail to support all claims, so citation support was judged separately.

See the [full comparison report](docs/COMPARISON.md) for the 16 individual results, separate indexing measurements, failure analysis, and conclusions. The recorded results and human judgments are in `data/evaluation/`.

To reproduce the comparison using your own configured Langfuse project, synchronize the evaluation dataset and run the measured comparison. Live runs use external services and should be performed after checking model availability and budget.

```bash
python -m scripts.sync_langfuse_dataset
python -m scripts.run_comparison --output /tmp/normandy-comparison-run.json
```

## Tests and development process

Two production functions were developed using test-driven development (TDD).

- `chunk_document()` processes paragraph boundaries, long passages, overlap, stable IDs, and invalid inputs.
- `retrieve()` coordinates embedding, FAISS search, and original passage mapping, including error and empty-input handling.

The Git history preserves the Red, Green, and Refactor commits for both functions. The latest documented offline regression run passed **278 tests** (250 unit tests and 28 integration tests).

Run the unit suite:

```bash
python -m unittest discover -s tests -v
```

Run the offline integration suites:

```bash
python -m unittest -v \
  integration_tests.test_querying_modules \
  integration_tests.test_system_pipeline \
  integration_tests.test_querying \
  integration_tests.test_indexing_pipeline \
  integration_tests.test_vector_index \
  integration_tests.test_lightrag_foundation \
  integration_tests.test_graph_querying
```

Inspect the TDD commit history:

```bash
git log --oneline --grep='^TDD'
```

## Repository structure

```text
investigator/          Indexing, retrieval, evidence selection, answering, and tracing
scripts/               Data collection, graph construction, and evaluation workflows
data/documents/        Fixed source documents and source metadata
data/graph/            Persisted LightRAG graph and indexes
data/tokenizers/       Local answering-model tokenizer assets
data/development/      Questions used during development
data/evaluation/       Held-out questions, expected answers, results, and judgments
tests/                 Unit tests
integration_tests/     Integration tests and explicit live service checks
docs/                  Architecture, roadmap, models, and experimental analysis
requirements.txt       Pinned Python dependencies
```

## Further reading

- [Architecture and design decisions](docs/ARCHITECTURE.md)
- [Development roadmap](docs/ROADMAP.md)
- [Model selection and experiments](docs/MODELS.md)
- [Ordinary RAG versus GraphRAG evaluation report](docs/COMPARISON.md)
