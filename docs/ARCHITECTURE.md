# Architecture and Design Decisions

## Scope

The AI Investigator answers questions about the Normandy campaign using a fixed local collection of 12 documents. Milestone 3 implements ordinary RAG. GraphRAG will be designed when its milestone requirements are available.

All decisions below record what the user has approved and why. Pending details are identified explicitly.

## Proposed Data Flow

### Indexing

```mermaid
flowchart LR
    A["Local documents"] --> B["Hybrid chunking"]
    B --> C["Passages with stable IDs and metadata"]
    C --> D["EmbeddingGemma 2 via Ollama"]
    D --> E["Persistent vector index"]
    C --> F["Persistent passage storage"]
```

### Querying

```mermaid
flowchart LR
    A["User question"] --> B["EmbeddingGemma 2 via Ollama"]
    B --> C["Vector search"]
    D["Persistent vector index"] --> C
    C --> E["Retrieved passage IDs"]
    F["Persistent passage storage"] --> G["Retrieved original text"]
    E --> G
    G --> H["Answering LLM"]
    H --> I["Citation validation"]
    F --> I
    I --> J["Answer and exact supporting quotes"]
```

## Approved Decisions

### AD-001 — Hybrid Chunking

- **Status:** Approved.
- **Decision:** Split documents using paragraph boundaries, group adjacent paragraphs within a size limit, split individual oversized paragraphs, and retain overlap between adjacent passages.
- **Detection:** A blank line separates paragraphs in the extracted text. Consecutive Markdown table rows should be kept together when they fit within the size limit.
- **Rationale:** The corpus contains narrative battle reports and structured order-of-battle tables. Preserving paragraph and table context helps keep commanders, military units, and relationships together while limiting the amount of text per passage.
- **Supporting metadata:** Each passage requires a stable passage ID, its parent document ID, exact source text, and the source URL.
- **Parameters:** Use up to 250 words per passage and up to 40 words of overlap between adjacent passages. Assign each passage a stable ID consisting of the document ID and a sequential passage number. The parameters are configurable for later development experiments.
- **Pending:** Precise word-counting and splitting rules, including preserving table context when an oversized table must be split.

### AD-002 — Local Embedding Model

- **Status:** Approved.
- **Decision:** Use Google EmbeddingGemma 2 via Ollama, with the existing model tag `embeddinggemma-2:270m`.
- **Model characteristics:** Text embedding model with 270 million parameters and a 768-dimensional default embedding space. The same model and compatible encoding configuration will be used for documents and user questions.
- **Rationale:** The model is already installed locally, avoids external embedding API calls, and is designed for semantic search and retrieval. Reusing the existing installation simplifies setup and satisfies the local-model requirement.
- **Verification:** The model tag was found in the local Ollama manifests. The live Ollama service could not be queried from the restricted network environment. A later real local integration test verified 768-dimensional embeddings. The relevant synthetic passage scored 0.835090 versus 0.539122 for an unrelated passage. Broader retrieval quality will be evaluated separately.
- **Reference:** [Ollama — EmbeddingGemma 2](https://ollama.com/library/embeddinggemma-2:270m).

#### Approved Embedding Module Interface

- `embed_passages(passages)` prepares document-passage text for the embedding model and returns vectors in the original passage order.
- `embed_query(question)` prepares a question for the same model and returns its query vector.
- `request_embeddings(texts)` is the shared transport and validation function, exposed for both retrieval methods. It calls Ollama's local embedding endpoint, checks the returned count and vector dimensions, and reports request or response errors.
- Prepare each input using the model's appropriate asymmetric retrieval prefix. The passages retain their original stored text, with the prefix applied only to the model input.

### AD-003 — Vector Index

- **Status:** Approved.
- **Decision:** Use FAISS through its Python interface for ordinary RAG vector retrieval.
- **Rationale:** The collection is small, and FAISS provides focused vector search and index persistence while allowing the application to control passage metadata and retrieval behavior.
- **Details:** The index type, similarity metric, and normalization are specified in AD-005. The result-to-passage mapping is specified in AD-006.
- **Reference:** [FAISS documentation](https://github.com/facebookresearch/faiss/wiki/Getting-started).

### AD-004 — Persistent Local Storage

- **Status:** Approved.
- **Decision:** Keep the original documents under `data/documents/`, store the passages and their metadata in `data/passages.json`, and persist the vector index and its embeddings in `data/vector_index.faiss` using FAISS's native index format.
- **Rationale:** The small, fixed collection can be stored locally without a separate database. Loading the saved passages and index at application startup avoids recalculating embeddings on every run.
- **Compatibility and reuse:** `passages.json` contains the ordered passage list and the source directory (relative to the output directory), chunk size, overlap, embedding model, and dimensions. If both artifacts exist and match the requested configuration, reuse them. If either is missing or the configuration differs, report an error and allow an explicit rebuild. Rebuild when changing the contents of a source collection. Stage both files before publishing and restore previous artifacts if publication fails.

### AD-005 — Retrieval Strategy

- **Status:** Approved.
- **Decision:** Use cosine similarity by L2-normalizing both passage and query embeddings and searching with FAISS `IndexFlatIP`. Start with a configurable Top-K value of 5 and order results by descending similarity.
- **Rationale:** Exact search is practical for the small collection and provides a reproducible ordinary-RAG baseline. Normalized inner products implement cosine similarity. A configurable Top-K limits the context sent to the answering model while permitting later experiments.
- **Pending:** Verify the vector dimensions and normalization when the embedding integration is implemented. Any subsequent retrieval tuning must use development questions.

### AD-006 — Index-to-Passage Mapping

- **Status:** Approved.
- **Decision:** Store the passages in `data/passages.json` in exactly the same order as their vectors are inserted into the FAISS index. Resolve each nonnegative FAISS result position to the passage at that position in the saved array. The passage's stable ID is preserved in its metadata.
- **Reload behavior:** Load the index and passages together, and verify that the number of vectors equals the number of saved passages before allowing retrieval.
- **Rationale:** Positional mapping avoids an additional database or lookup structure and is appropriate for the small, fixed collection. Consistent ordering and count validation reduce the risk of displaying evidence from the wrong passage.
- **Validation:** On reload, check the saved configuration, passage schema, unique passage IDs, index dimensions, and matching vector/passage counts. Reject incomplete saved artifacts and allow explicit rebuilding.

### AD-007 — Indexing Modules and Reusability

- **Status:** Approved.
- **Decision:** Divide indexing into four Python modules with the following responsibilities.

| Module | Responsibility |
|---|---|
| `chunking.py` | Convert documents into passages, assign stable IDs, and preserve source metadata. |
| `embeddings.py` | Convert passage texts into embedding vectors through local Ollama. Reuse the same interface for query text later. |
| `vector_index.py` | Build, search, save, and reload the FAISS index. |
| `indexing.py` | Coordinate the complete indexing workflow, accept a configurable document collection path and chunking parameters, and persist both outputs. |

- **Data flow:** The orchestrator passes documents to chunking, passes the resulting text to the embedding module, inserts the returned vectors into the index in passage order, and saves the index and passage store together.
- **Rationale:** Isolating the responsibilities makes the indexing pipeline testable and reusable with another collection that follows the same input schema. The modules do not depend on Normandy-specific content.
- **Indexing interface:** `load_documents()` validates source JSON records. `_build_pipeline()` coordinates chunking, embedding, and index construction. `_load_pipeline()` restores compatible saved artifacts. `build_or_load_index()` selects the build or load path using configurable collection and output locations and chunking parameters.

### AD-008 — TDD Function

- **Status:** Approved.
- **Decision:** Develop `chunk_document()` in `chunking.py` using test-driven development as required by Milestone 2.
- **Rationale:** The function implements multiple substantive rules for splitting text, preserving source context, generating stable passage IDs, and handling boundary cases. The indexing pipeline will call this function in production, and its tests can use fixed local inputs without API access.
- **Process:** Identify behaviors before implementation. For each selected behavior, use a separate failing-test commit and passing-implementation commit. Include at least one genuine refactoring commit and preserve the history on GitHub. The user may choose to apply TDD to additional functions after evaluating this experience.

### AD-009 — Querying Module Boundaries

- **Status:** Approved.
- **Decision:** Divide Ordinary RAG querying into the following modules.

| Module | Responsibility |
|---|---|
| `retrieval.py` | Convert questions into embeddings, invoke vector search, and resolve result positions to ranked source passages. |
| `llm_client.py` | Manage communication with the answering language model. |
| `answering.py` | Construct the evidence-grounded prompt and parse the structured model answer. |
| `citations.py` | Validate cited passage IDs and extract exact supporting text from saved passages. |
| `querying.py` | Coordinate retrieval, answering, citation validation, and the interactive CLI. |

- **Rationale:** Separating retrieval from answer generation and evidence handling makes each component independently testable. The answering and citation components can be reused when GraphRAG provides a different retrieval implementation.

### AD-010 — Test-Driven Retrieval

- **Status:** Approved.
- **Decision:** Develop the ordinary-RAG retrieval function using TDD, with distinct Red and Green commits for its tested behaviors.
- **Rationale:** Retrieval connects query embedding, vector search, and passage storage. Tests must verify that search positions, scores, and source metadata remain associated with the correct passages.
- **Approved behavior sequence:** Normal ranked retrieval and metadata, invalid position or index/passage count handling, then empty inputs and propagation of dependency failures. The public interface is `retrieve(question, index, passages, top_k=5)`. Return the ranked original passage records with scores.

### AD-011 — Initial Answering Model Provider

- **Status:** Approved.
- **Decision:** Use OpenRouter as the first answering LLM provider.
- **Implementation direction:** Keep the language model client focused on accepting a prompt, sending an authorized request to OpenRouter's chat-completions endpoint, validating the provider response, and returning the generated text. Keep model selection configurable. Prompt construction and citation processing remain in their dedicated modules.
- **Rationale:** OpenRouter provides access to multiple language models through one API. A small client interface allows model selection to change without changing the retrieval and answering workflow.
- **Constraints:** Read the course API key from local environment configuration, maintain bounded output and request timeouts, avoid logging secrets, and check the course budget before live requests.
- **Implementation:** `investigator/llm_client.py` exposes `generate(prompt, model)` using Python's standard-library HTTP client. It reads `OPENROUTER_API_KEY` from the environment or local `.env`, limits output to 512 tokens, sets a 60-second request timeout, and returns the generated text. The transport is verified with offline unit tests.
- **Selected free model:** `nvidia/nemotron-3.5-super-vl:free`. The selection is based on document understanding and JSON-schema support. Model IDs, pricing, and verification status are tracked in [MODELS.md](MODELS.md).
- **Verification:** The live transport integration test passed with the selected free model. The generated text matched the expected response and the request completed in 1.43 seconds.
- **Communication logging:** Record the requested model, prompt length, timeout, output-token limit, response HTTP status, generation ID, served model, provider, finish reason, elapsed time, and available token usage and cost. Log request failures with elapsed time. The usage metadata is read from the response under OpenRouter's [usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting) contract. The diagnostic logging is verified offline, with credentials, raw prompts, and generated text excluded.
- **Reasoning trial:** Send `reasoning: {"enabled": false}` for the current smoke-test attempt. Q01 initially exhausted the 512-token output limit with default reasoning and produced invalid JSON. With reasoning disabled and the same prompt and limit, the full live smoke check passed using 63 completion tokens and two validated citations. The client logs reasoning-token counts and a warning on output-limit truncation, and the parser records JSON error location and Markdown-fence detection. The permanent setting remains pending the user's independent run and review. See [MODELS.md](MODELS.md) for measured results.
- **Pending:** Paid-model selection.

### AD-012 — Answering Prompt and Response Contract

- **Status:** Approved; prompt construction, response parsing, and answering orchestration implemented and verified offline.
- **Decision:** `answering.py` exposes `build_prompt(question, passages)`, `parse_response(response)`, and `answer_question(question, passages, model)`. The first builds the prompt, the second validates and parses model output, and the third coordinates the two functions with the language model client.
- **Prompt input:** The original question and ranked passage records containing only the passage ID, title, and text are serialized as JSON. The instructions require evidence-grounded answers and explanations of missing, unclear, or conflicting information. An empty passage list is supported; blank questions are rejected.
- **Response contract:** A JSON object containing an `answer` string and a `citation_ids` array of strings. An empty citation list represents a lack of supporting passages. Citation ID validation and exact quotation extraction belong to `citations.py`.
- **Response validation:** `parse_response` validates the JSON syntax, object structure, required fields, and nonempty string values. It returns the two required fields and raises a descriptive `ValueError` for malformed model output. The querying CLI will catch the error, report it, and allow another question.
- **Rationale:** This contract preserves the retrieved evidence and enables deterministic parsing and source validation independently of the model provider.
- **Orchestration:** `answer_question` passes the constructed prompt and requested model to the language model client, parses its response, and propagates transport or validation errors to the caller. Six offline orchestration tests passed using a mocked model call and the real prompt builder and parser.
- **Live verification:** All three answering integration scenarios passed using the selected free model and synthetic passages. They covered supported answers, conflicting evidence, and missing information with the expected citation IDs. Results are recorded in [MODELS.md](MODELS.md).

### AD-013 — Citation Resolution

- **Status:** Approved; implemented and verified offline.
- **Decision:** `citations.py` exposes `resolve_citations(citation_ids, passages)` to resolve model-provided citation IDs against the retrieved passage records for the current question.
- **Output:** Each returned citation contains the original passage ID, exact saved passage text, and source URL. Citations preserve the model's first-occurrence order, with duplicates removed.
- **Error handling:** A citation ID outside the retrieved set raises a descriptive `ValueError`. An empty citation list returns an empty result. The querying pipeline reports validation failures and allows another question.
- **Rationale:** Restricting citation resolution to retrieved evidence prevents unsupported source IDs from being displayed and ensures that quotations come directly from the saved passages.

### AD-014 — Ordinary RAG Querying CLI

- **Status:** Approved; implemented and verified with offline unit and integration tests.
- **Decision:** `querying.py` has three functions. `query` runs retrieval, answering, and citation resolution in sequence. `display_result` presents the answer and exact saved evidence. `main` loads the index once and manages the interactive question loop.
- **Configuration:** The CLI defaults to the selected free NVIDIA model and five retrieved passages. The model, Top-K, source directory, index directory, chunk size, and overlap are configurable through command-line arguments.
- **User interaction:** Display the selected method and model, announce retrieval and generation, and display the answer and the original passage IDs, quotes, and URLs. Indicate when no supporting passages are available. Empty questions are ignored, `exit` or `quit` ends the session, and a query failure allows the next question.
- **Rationale:** Loading the index once supports repeated questions without rebuilding embeddings. Keeping answer orchestration, presentation, and session handling separate permits deterministic testing and prepares the CLI for the future GraphRAG retrieval method.
- **Verification:** Sixteen querying unit tests and two CLI integration tests passed. The integration tests use real saved FAISS artifacts and all production querying components with mocked model HTTP responses. A startup and exit smoke check also reused the actual Normandy index containing 110 passages.
- **Entry point:** `.venv/bin/python -m investigator.querying`
- **Integration layers:** The querying-only integration exercises the production retrieval, answering, transport, citation, and display modules with a prepared FAISS fixture. The full-system integration builds a temporary index from the fixed Normandy documents and runs the CLI with all four development questions. Both mock the model HTTP boundaries; deterministic vectors and canned answers verify system behavior. Live model and retrieval quality verification is a separate pending step.

### AD-015 — GraphRAG Implementation

- **Status:** Approved.
- **Decision:** Use LightRAG (`lightrag-hku`) for GraphRAG construction and retrieval.
- **Rationale:** LightRAG provides graph extraction, entity and relationship retrieval, persistent storage, and retrieval-only capabilities. It fits the small fixed Normandy corpus and is the implementation suggested by the assignment. The project can reuse its existing answer generation and citation validation components.
- **Version:** `lightrag-hku==1.5.8` is pinned in `requirements.txt` and installed in the project's Python 3.12.3 virtual environment. Dependency checks, LightRAG and storage adapter imports, 182 unit tests, and 15 offline integration tests passed.
- **Pending:** Extraction model quality, indexing budget, and implementation verification.
- **References:** [LightRAG paper](https://arxiv.org/abs/2410.05779) and [Python core documentation](https://github.com/HKUDS/LightRAG/blob/main/docs/ProgramingWithCore.md).

### AD-016 — Shared Passage Collection

- **Status:** Approved.
- **Decision:** Build the LightRAG graph from the existing 110 saved passages in `data/passages.json`, preserving their original document associations, text, source URLs, and stable passage IDs. Use an ingestion adapter and explicit provenance mapping if LightRAG assigns internal chunk identifiers.
- **Rationale:** Both retrieval methods should use the same evidence granularity and original source references. Reusing the established chunking avoids unnecessary reprocessing and allows direct comparison of retrieved passage IDs against the previously prepared evaluation data.
- **Verification:** The synthetic foundation integration verified `ainsert_custom_chunks()` in LightRAG 1.5.8. It accepts caller-provided text chunks and document IDs and creates document-scoped internal chunk IDs. Relationship `source_id` values resolve to original text and document IDs in `text_chunks`. They survived reopening the graph. The library labels the custom-chunk API deprecated.
- **Passage loading:** `investigator/graph_indexing.py` exposes `load_passages()`, which groups the original passage records by document ID, preserving their saved order and exact content. It reuses `load_saved_passages()` from `investigator/indexing.py` for validation of required metadata and unique passage IDs. A read-only check confirmed all 110 records across 12 documents were preserved.
- **Production ingestion:** Use the supported context-aware custom chunking selector `C` through `apipeline_enqueue_documents()` and `apipeline_process_enqueue_documents()`. `ingest_passages()` binds a callback that supplies existing passages in saved order, with unique document-scoped chunk IDs, original `passage_id`, and `source_url`. LightRAG stores the metadata in `text_chunks`, and relationship `source_id` references those records. The library's `file_path` is a document filename label, and `source_url` explicitly stores the exact URL. The function checks processed status and stored evidence mappings before returning.
- **Verification:** The updated synthetic integration exercised production ingestion, persisted graph and vector stores, reopened the graph, and retrieved exact evidence with original passage IDs and URLs. Repeated identical text retained distinct chunk IDs and both source references. All 110 saved passage texts and URLs matched their original documents in a read-only check. All 207 unit and 17 offline integration tests passed.
- **Pending:** Implement full graph build/load orchestration and verify extraction against the real collection in P16.3–P16.5.

### AD-017 — Military Knowledge Graph Schema

- **Status:** Approved.
- **Decision:** Guide LightRAG entity and relationship extraction using the following domain vocabulary.

| Entity type | Meaning |
|---|---|
| `PERSON` | A commander or other relevant person. |
| `MILITARY_UNIT` | A military formation or unit. |
| `MILITARY_OPERATION` | A battle, campaign, or military operation. |
| `LOCATION` | A relevant geographic location. |
| `MONTH_YEAR` | A month and year, such as June 1944. |
| `COUNTRY` | A country associated with a force or coalition. |
| `ARMED_FORCE` | A national military service or armed organization. |
| `COALITION` | A wartime coalition, such as the Allies or Axis. |
| `OTHER` | Another relevant entity that does not fit the specific types. |

| Relationship | Meaning |
|---|---|
| `COMMANDS` | A person commands a military unit. |
| `SUBORDINATE_TO` | A military unit reports to another military unit. |
| `PARTICIPATED_IN` | A unit or person participates in an operation. |
| `ATTACKED` | A military unit attacks a target. |
| `DEFENDED` | A military unit defends a target. |
| `CAPTURED` | A military unit captures a target. |
| `OCCURRED_AT` | An operation takes place at a location. |
| `OCCURRED_IN` | An operation takes place during a month and year. |
| `SUCCEEDED` | A person succeeds another person in command. |
| `BELONGS_TO_FORCE` | A military unit belongs to an armed force. |
| `FORCE_OF` | An armed force belongs to a country. |
| `MEMBER_OF_COALITION` | A country is affiliated with a wartime coalition. |

- **Temporal resolution:** Represent graph dates at month-year precision and retain supported temporal context in relationship descriptions. Preserve the original passage text at its original precision for citation and evidence display.
- **Rationale:** The schema captures command hierarchy, battlefield activity, nationality, and coalition affiliation within the approved research scope. Distinguishing operational subordination from national and coalition affiliation helps avoid conflating those relationships.
- **Implementation:** `investigator/graph_schema.py` defines the nine entity types and twelve relationship categories and generates guidance for `create_client()` via LightRAG's `addon_params['entity_types_guidance']` interface. The guidance specifies exact relationship keywords and explicit subject-to-target descriptions so directional semantics survive LightRAG's endpoint reordering. It also defines month-year precision, evidence grounding, and uncertainty and conflict preservation. LightRAG normalizes stored entity types to lowercase.
- **Verification:** A schema unit test checks the complete approved vocabulary, directions, and grounding and temporal rules. The foundation integration verifies the generated guidance reaches the OpenRouter HTTP boundary and the mocked domain-specific records persist and remain retrievable with their evidence. All 202 unit and 16 offline integration tests passed.
- **Pending:** Verify extraction quality, temporal precision, and provenance on a small real sample before processing the full collection. The prompt guides the model's extraction; strict content validation and pilot results remain to be assessed.

### AD-018 — Shared Language Model

- **Status:** Approved.
- **Decision:** Ordinary RAG and GraphRAG use the same answering model and answer instructions. The initially selected model is `nvidia/nemotron-3.5-super-vl:free`. Use this model for the initial LightRAG entity and relationship extraction trial as well.
- **Rationale:** Holding the answering model and instructions constant permits comparison of the retrieval methods. Using the existing model for the extraction trial reuses the verified OpenRouter integration.
- **Transport implementation:** Both methods share `investigator/llm_client.py`. Its `generate()` function accepts optional system instructions, chat history, output limits, and text or JSON object response formats. Ordinary RAG retains its existing 512-token request and provisional disabled reasoning setting. The asynchronous `generate_for_lightrag()` adapter in `investigator/lightrag_llm.py` delegates to this transport in a worker thread, clamps requested output tokens to the configured role limit, and rejects truncated responses. LightRAG manages its own prompts and cache.
- **Full-build pacing decision:** `track_requests()` enforces a shared `requests_per_minute` pace across worker threads, counts failed attempts toward the call budget, and releases the usage lock while waiting. `create_client()`, `ingest_passages()`, and `build_or_load_graph()` accept `max_concurrency` for LightRAG's LLM queues and document processing, while retaining one additional extraction pass (`entity_extract_max_gleaning=1`).
- **Extraction model and output-limit decision:** The user approved `deepseek/deepseek-v3.2` for graph construction while keeping the shared answering model unchanged. A three-passage pilot confirmed clean schema compliance (58/58 approved entity types, 52/54 approved relationship keywords), zero unresolved source references, elimination of the unsupported relations observed with the free model, and a reported cost of 0.009218 credits (see [MODELS.md](MODELS.md)). An initial full-corpus attempt with `extraction_output_tokens=2048` truncated dense Order of Battle passages (`finish_reason=length`) and surfaced a silent provider error (`HTTP 200` with `finish_reason="error"`). The user approved raising `extraction_output_tokens` to `6144` while preserving LightRAG's default 40-entity / 100-record extraction caps, and `investigator/llm_client.py` now explicitly rejects `finish_reason="error"` responses. Full-corpus extraction completed in two waves via resume (`292` succeeded / `3` HTTP 504 calls, `0` truncations, max `4,434` output tokens, `1,167,403` total tokens, `0.33930437` credits). `scripts/build_graph.py` defaults now match the persisted graph (`deepseek/deepseek-v3.2`, `extraction_output_tokens=6144`).
- **Pending:** Any later answering-model change applies to both retrieval methods. The user approved keeping `reasoning` disabled by default for M4 after verifying `12/12` clean structured responses on the live dual-method development run (see [MODELS.md](MODELS.md)); optional reasoning configuration remains available for M5 comparison.

### AD-019 — Local Graph Storage

- **Status:** Approved.
- **Decision:** Use LightRAG's local NetworkX/GraphML graph storage. Keep its supporting vector, key-value, and document-status artifacts in a local project storage directory using file-backed implementations.
- **Rationale:** The fixed collection has 12 documents and 110 passages. Local file-based storage avoids operating a separate database server and supports inspecting and persisting the graph for this exercise.
- **Implementation:** `data/graph/` is the default workspace directory. `create_client()` in `investigator/lightrag_client.py` configures NetworkX, FAISS, and JSON-backed key-value, configuration, and document-status storage. `open_client(client)` uses an asynchronous context manager to initialize and finalize the storages on the same event loop. Create a fresh client for each opening of a workspace.
- **Verification:** Real local storages initialized, finalized, and reopened in a temporary workspace. The configuration and a test cache record survived reopening; the ordinary vector-index fixture was preserved. A separate smoke check initialized and finalized all 13 storages twice using LightRAG's actual cached tokenizer, with model HTTP calls disabled.
- **Foundation integration:** Two synthetic documents produced a persisted three-node, two-edge GraphML graph and three populated FAISS indexes. Reopening required no model requests. Hybrid retrieval recovered both original chunks and their relationship references.
- **Build and load lifecycle:** `build_or_load_graph()` records a workspace's collection and extraction configuration in `graph_metadata.json`. A new workspace is marked `building` before ingestion; completed builds store their artifact list and become `ready` via an atomic metadata replacement. Compatible ready workspaces restore and validate the original passage mapping through the local storages. Incomplete builds resume and explicitly request one retry for failed LightRAG documents. Existing completed documents are preserved. Missing artifacts, absent or invalid metadata in a populated workspace, and mismatched configuration produce errors.
- **Verification:** An intentionally failed synthetic extraction recovered on a subsequent build, and a ready synthetic graph reloaded without model requests. All 208 unit and 19 offline integration tests passed.
- **Full-corpus verification:** Built and persisted the complete 12-document, 110-passage Normandy graph in `data/graph/` (`1,435` entities, `1,889` relationships, `110/110` referenced passages, `0` unresolved sources, `status: "ready"`). Verified resume recovery after five documents timed out in Wave 1 and verified zero-call reload (`Action: LOADED`, `0.35s`, `0` OpenRouter and `0` Ollama requests). With user approval, `data/graph/` artifacts are tracked in Git while `/data/graph/kv_store_llm_response_cache.json` is excluded in `.gitignore`.

### AD-020 — Shared Local Embedding Model

- **Status:** Approved.
- **Decision:** Use the existing Ollama model `embeddinggemma-2:270m` for LightRAG entity, relationship, and chunk embeddings, with 768 output dimensions.
- **Rationale:** Reusing the verified local embedding model keeps semantic representation comparable across retrieval methods and avoids introducing a paid embedding dependency. LightRAG's embedding indexes will be built for its own entities, relationships, and chunks.
- **Implementation:** `investigator/lightrag_embeddings.py` exposes `embed_for_lightrag(texts, context)`. It applies the document prefix (`title: none | text: ...`) to indexed graph content without a separate title, or the existing question-answering query prefix to search queries. It uses the shared `request_embeddings()` transport through `asyncio.to_thread` and returns an ordered, finite `float32` NumPy matrix of shape `(N, 768)`, including `(0, 768)` for an empty batch. Ordinary RAG's passage and query formatting remain compatible.
- **Verification:** Six adapter tests passed, including the actual LightRAG `EmbeddingFunc` interface with mocked Ollama responses. All 196 unit tests and 15 offline integration tests passed.
- **Client binding:** `create_client()` binds the adapter as a 768-dimensional `EmbeddingFunc` with asymmetric query/document support and explicit model identity. Local FAISS storage initialization and embedding-space baseline creation succeeded. Initial embedding batch size is 10, model-call concurrency is one per role, embedding concurrency is one, and document insertion concurrency is one. The final role-specific output limits will be assessed in the extraction pilot.
- **Foundation integration:** Real FAISS indexes stored and reloaded seven total 768-dimensional vectors (three entities, two relationships, two chunks) generated by the mocked Ollama endpoint. Hybrid retrieval used the query-prefix embeddings and returned the expected evidence.
- **Full-corpus verification:** Embedded all 1,435 entities, 1,889 relationships, and 110 chunks in `data/graph/` using local Ollama `embeddinggemma-2:270m` (768 dimensions) and verified reload without repeating embedding requests. Live query embedding verification for GraphRAG remains in P17/P20.

### AD-021 — LightRAG Hybrid Retrieval

- **Status:** Approved.
- **Decision:** Use LightRAG's `hybrid` query mode for GraphRAG retrieval, combining entity-focused local retrieval and relationship-focused global retrieval. Extract the retrieved evidence and pass it to the project's common answering and citation pipeline.
- **Rationale:** Hybrid retrieval exploits both levels of the knowledge graph and provides the graph-based comparison method for the existing Ordinary RAG vector retrieval.
- **Verification:** `aquery_data()` with `QueryParam(mode="hybrid")` retrieved three entities, two relationships, and two exact source chunks from the reopened synthetic graph. The test verified keyword extraction through OpenRouter, search through the existing local embedding adapter, and source-ID resolution without a final answering-model request.
- **Retrieval interface:** `investigator/graph_retrieval.py` exposes asynchronous `retrieve_graph(question, client, top_k=5, chunk_top_k=5)`. It invokes LightRAG's structured Hybrid retrieval, disables reranking, retains ordered entity, relationship, chunk, reference and metadata records, validates the response shape and identifiers, and reports errors or empty evidence. The caller supplies an initialized client. The synthetic foundation integration exercised the production adapter with 228 unit and 22 offline integration tests passing.
- **Evidence resolution:** `resolve_graph_evidence(retrieved, client, passages)` resolves direct chunk references and each relationship's source IDs through the stored `text_chunks` records, including supporting chunks absent from the initial retrieved chunk list. Exact source text, document identity, and source URL are verified against the original saved passages. The result preserves retrieval order, attaches original IDs to chunks and relationships, and provides an ordered, deduplicated `passages` list for downstream evidence selection. Missing or inconsistent source records raise errors. All 234 unit and 22 offline integration tests passed.
- **Offline integration verification:** P17.3 exercised real persisted graph storage and Hybrid search with mocked model endpoints. A synthetic command-and-capture chain was recovered across two documents while an unrelated third document was excluded. The local/global searches used separate query keywords, and one directly returned chunk was supplemented with the second supporting passage from relationship provenance. Resolution retained retrieval order and deduplicated the evidence. All 234 unit and 23 offline integration tests passed.
- **Live verification (P20.3):** Verified Hybrid retrieval, relationship provenance, and shared answering on all four Normandy development questions (`Q01`, `Q04`, `Q07`, `Q12`) against `data/graph/` with `nvidia/nemotron-3.5-super-vl:free` (`Status: PASS`, `12/12` calls, `0.00000000` credits). Observed limitations (terse `Q07` answer, broad global-command relations in `Q04`, single-document `Q07` coverage) are documented in [MODELS.md](MODELS.md) for M5 comparison.

### AD-022 — Shared Answering-Model Tokenizer

- **Status:** Approved and verified (P18.1).
- **Decision:** Use the NVIDIA Nemotron 3.5 Super VL tokenizer matching the selected answering model for evidence-token counting in both Ordinary RAG and GraphRAG. Obtain the tokenizer assets from the official model repository and use them locally without downloading model weights.
- **Verified tokenizer identity and convention:**
  - **Repository:** `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (`gated=False`).
  - **Revision (`sha`):** `fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe`.
  - **Local assets:** `data/tokenizers/nemotron-3.5-super-vl/tokenizer.json` (17,077,366 bytes, SHA-256 `d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299`) and `tokenizer_config.json` (619 bytes, `TokenizersBackend`, `model_max_length=1048576`).
  - **Runtime & counting convention:** Pinned `tokenizers==1.0.0` in `requirements.txt`. `investigator/evidence_budget.py` loads the local file via `Tokenizer.from_file(...).compile()` with no network access and counts serialized evidence tokens via `encode(text, add_special_tokens=False)` (`is_estimate=False`).
  - **Corpus verification (`M4-09`):** All 12 fixed source documents total `24,906` tokens (min `657`, max `5,531`); all 110 saved passages total `30,509` tokens (min `21`, median `282`, avg `277.4`, max `517`), confirming the collection substantially exceeds the 2,000-token evidence allowance.
- **Internal LightRAG tokenizer:** The user approved using LightRAG's default `o200k_base` tokenizer for its internal processing. Downloaded the 3,613,922-byte public vocabulary into LightRAG's default local cache (`~/.tiktoken_cache`) and verified encode/decode and real client initialization. This is internal processing configuration. The shared evidence allowance and reported evidence-token counts use the NVIDIA tokenizer specified above.
- **Rationale:** The answering model's tokenizer is the most direct way to count its input evidence. Sharing the tokenizer and counting rules gives both retrieval methods the same exact evidence allowance without needing estimation.
- **Verification (P20.3):** Live dual-method verification confirmed exact single-token agreement between local `Evidence (JSON):` counts and OpenRouter's served `input_tokens` across all four development questions (identical per-question overhead delta `164`, `173`, `167`, `173` across both methods). With user approval, `data/tokenizers/nemotron-3.5-super-vl/` is tracked in Git for offline reproducibility.
- **Reference:** [NVIDIA model repository](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16).

### AD-023 — Graph-Aware Answering Evidence

- **Status:** Approved.
- **Decision:** GraphRAG supplies both relevant graph relationships and their original supporting passages to the common answering module. Include relationship descriptions, entity identifiers or names, and mapped stable passage IDs where needed to establish provenance. The original passage text remains the authoritative source for displayed quotations and citation validation.
- **Rationale:** Graph relationships expose connections across documents and their source passages let the answering model ground its claims in the original evidence. Both methods retain the same answering model and fixed answer instructions.
- **Constraint:** Graph descriptions, source labels, passage IDs, and original passage text all count toward the shared 2,000-token evidence allowance. The evidence budget must preserve the connection between a selected relationship and its supporting source evidence.
- **Implementation:** `serialize_evidence()` in `investigator/evidence_budget.py` serializes approved passage fields (`passage_id`, `title`, `text`) and, when present, normalized graph relationships (`source`, `target`, `keywords`, `description`, `passage_ids`) as `indent=2` JSON, excluding evaluation fields. `investigator/answering.py` uses one shared `FIXED_ANSWER_INSTRUCTIONS` constant for both modes and separates `Question:` from `Evidence (JSON):` so the counted `serialized_evidence` string appears verbatim in the prompt. `investigator/querying.py` wires both modes into this shared pipeline and displays graph nodes, relationships, supporting passage IDs, and deduplicated original supporting passages in CLI output (P19).
- **Verification (P20):** Verified offline in `integration_tests/test_graph_querying.py` and live in `scripts/check_live_m4.py` across `Q01`, `Q04`, `Q07`, and `Q12`.

### AD-024 — Relevance-Ordered Evidence Budget

- **Status:** Approved and implemented (P18.2–P18.4).
- **Decision:** Select evidence by relevance to the question up to a shared 2,000-token limit, measured on the final serialized evidence (`Evidence (JSON):`, `indent=2`) with the verified NVIDIA Nemotron tokenizer (`AD-022`), keeping the question and fixed instructions outside the allowance.
  - **Ordinary RAG (`select_ordinary_evidence`):** Order passages by descending cosine `score` with deterministic tie-breaking by ascending `passage_id`; deduplicate by `passage_id`; select complete passages using a **`Skip`** overflow policy (skip non-fitting items and try smaller subsequent items).
  - **GraphRAG (`select_graph_evidence`):** First traverse LightRAG `relationships` in returned retrieval order, pairing each relationship with its supporting original passages (deduplicated). If a hub relationship references more passages than fit, include fitting supporting passages in order (requiring at least one supporting passage) and trim the relationship's `passage_ids` to only those included in the budget so no out-of-budget ID can be cited. Next, fill remaining budget from LightRAG's direct `chunks` in returned order (deduplicated) using the **`Skip`** policy.
- **Rationale:** Relevance ordering prioritizes useful evidence under the instructor's allowance, prioritizes GraphRAG's multi-hop relationships while keeping every relationship grounded in at least one original passage, and prevents wasted budget without ever splitting original source passages.
- **Verification:** `tests/test_evidence_budget.py` and `tests/test_answering.py` verified empty input, exact token boundary, `Skip` overflow, tie-breaking, shared passage deduplication, hub trimming, identical fixed instructions across modes, verbatim serialized evidence accounting, exclusion of `expected_answer`, and citation validation against budgeted passages only. All 240 unit and 15 Ordinary RAG offline integration tests passed.
- **Verification (P20):** Verified offline in `integration_tests/test_graph_querying.py` and live in `scripts/check_live_m4.py` across all four development questions (`1,484`–`1,999` / `2,000` tokens).

### AD-025 — GraphRAG Module Boundaries

- **Status:** Approved.
- **Decision:** Add four modules to the existing application, with responsibilities as follows.

| Module | Responsibility |
|---|---|
| `lightrag_client.py` | Configure and initialize LightRAG, local storage, and existing model adapters. |
| `graph_indexing.py` | Ingest the saved passages, build and persist the graph, and preserve passage provenance. |
| `graph_retrieval.py` | Execute Hybrid retrieval, resolve LightRAG's graph and chunk references to original passage IDs, and return graph-aware evidence. |
| `evidence_budget.py` | Serialize, count, and select evidence under the shared allowance for both retrieval methods. |

- **Indexing flow:** The saved passages are passed to `graph_indexing.py`, which uses `lightrag_client.py` to perform extraction, embedding, and storage. The LLM and embedding adapters reuse the existing OpenRouter and Ollama integrations with appropriate role-specific request settings.
- **Querying flow:** `querying.py` invokes either `retrieval.py` or `graph_retrieval.py`, applies `evidence_budget.py`, and calls the common `answering.py` and `citations.py`. Pass only the evidence selected under the budget to answering and citation validation. Keep graph relationship-to-passage provenance available for inspection in the CLI.
- **Rationale:** Distinct construction, retrieval, evidence selection, and answering responsibilities allow focused offline tests and reuse of the verified Ordinary RAG workflow.

### AD-026 — CLI Retrieval Method Selection

- **Status:** Approved and implemented (P19.1–P19.3).
- **Decision:** Offer Ordinary RAG and GraphRAG selection when starting the interactive CLI (`select_method()`). Also provide `--method {ordinary,graph}` for automated runs, along with `--graph-dir`, `--chunk-top-k`, `--token-limit`, and optional `--keyword-model` (defaulting to `--model`). Keep the selected method for subsequent questions in the session, validate persisted graph readiness (`validate_ready_graph()`) without rebuilding during querying, display tokenizer identity and evidence-token counts, display inspectable graph nodes/relationships and deduplicated original supporting passages in GraphRAG mode, and continue to support exit and recoverable query errors.
- **Rationale:** Interactive selection meets the assignment's usability requirement, while an explicit method argument enables controlled and repeatable evaluation.
- **Verification:** Verified in `tests/test_querying.py`, `integration_tests/test_querying.py`, `integration_tests/test_querying_modules.py`, `integration_tests/test_system_pipeline.py`, `--help`, and `validate_ready_graph()` on the persisted Normandy graph (`110` passages).
- **Verification (P20):** Verified offline (`integration_tests/test_graph_querying.py`, both interactive choices `1`/`2` and `--method`) and live (`scripts/check_live_m4.py`).

### AD-027 — LightRAG FAISS Vector Storage

- **Status:** Approved.
- **Decision:** Configure LightRAG with its built-in `FaissVectorDBStorage` for local vector storage. Let LightRAG manage its own entity, relationship, and chunk vector indexes; retain the existing Ordinary RAG passage index separately.
- **Rationale:** Both retrieval methods use the same vector-search technology and existing local FAISS dependency. The LightRAG-provided storage adapter handles its own index metadata and lifecycle without introducing a separate database service.
- **Verification:** The `FaissVectorDBStorage` import succeeded with LightRAG 1.5.8, FAISS 1.16.1, and NumPy 2.5.5. The existing dependency versions were retained and all offline regression tests passed.
- **Foundation integration:** Verified the populated entity, relationship, and chunk FAISS files individually, including vector counts and 768-dimensional index configuration, and retrieved the expected structured evidence after reopening all three indexes. See P15.5.
- **Full-corpus verification:** Verified populated entity (`1,435` vectors), relationship (`1,889` vectors), and chunk (`110` vectors) FAISS indexes in `data/graph/` and zero-call reload. Live Hybrid retrieval verification remains in P17/P20.
- **Reference:** [LightRAG FAISS storage documentation](https://github.com/HKUDS/LightRAG/blob/main/docs/ProgramingWithCore.md#using-faiss-storage).

### AD-028 — Langfuse Cloud Observability and Evaluation Dataset

- **Status:** Approved (M5).
- **Decision:** Use Langfuse Cloud (free Hobby Plan, no credit card required) with the pinned Python SDK (`langfuse==5.3.0`) to store the 8-question evaluation dataset (`normandy-evaluation-8`) and trace both Ordinary RAG and GraphRAG comparison runs. Load `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` exclusively from environment variables / local `.env` (gitignored).
- **Rationale:** Langfuse's backend uses PostgreSQL, ClickHouse, Redis, and object storage; Langfuse Cloud avoids operating a heavy multi-container Docker stack on the user's machine while satisfying `T05`, `M5-01`, `M5-02`, and `B05`.
- **Dataset isolation:** Each dataset item stores only `question_id` and `question` in `input` and stores `expected_answer` and `supporting_passage_ids` in `expected_output`. Measured query runs consume only `question` and never open `expected_answers.json` or pass `expected_output` into retrieval indexes or prompts (`M1-09`).

### AD-029 — Cache-Free Measured Runs and Separated Human Judgment Workflow

- **Status:** Approved (M5).
- **Decision:** Run all 16 measured comparison queries (8 evaluation questions x 2 methods) using `nvidia/nemotron-3.5-super-vl:free` (`reasoning=false`, shared `FIXED_ANSWER_INSTRUCTIONS`, 2,000-token evidence budget, verified exact NVIDIA Nemotron tokenizer, no conversation history) while reusing persisted indexes (`data/vector_index.faiss`, `data/graph/`) and explicitly disabling LightRAG's LLM/query cache (`enable_llm_cache=False`, `M5-04`). Separate execution (`scripts/run_comparison.py`, zero access to `expected_answers.json`) from human judgment and Langfuse scoring (`scripts/score_comparison.py`, zero LLM imports/calls), displaying full cited passage texts alongside expected answers so the user enters both required judgments (`M5-06`) before generating the 16-row comparison table and separate indexing table (`M5-07`–`M5-09`).
- **Rationale:** Disabling LightRAG's LLM cache ensures every GraphRAG run genuinely performs keyword extraction and answer generation. Separating execution from scoring structurally prevents expected-answer leakage into prompts while syncing human judgments cleanly to Langfuse traces and reproducible Markdown tables.

### AD-030 — Human Judgment Rubric and Idempotent Langfuse Score Sync

- **Status:** Approved (M5, P24).
- **Decision:** Record human judgments in `scripts/score_comparison.py` using two `CATEGORICAL` Langfuse scores per trace: `answer_correctness` (`correct`, `partly correct`, `incorrect`) and `citation_support` (`supported`, `not supported`, `no citations (n/a)`), uploaded idempotently with deterministic `score_id = "<trace_id>:<metric>"` and optional reviewer comments. Persist judgments incrementally to `data/evaluation/comparison_judgments.json` so sessions can pause and resume safely, then render `docs/COMPARISON.md` with one row per `(question, method)` plus a separate indexing table.
- **Rationale:** Distinguishing `no citations (n/a)` from `not supported` separates genuine citation-faithfulness failures from valid zero-citation missing-information answers (`Q10`, `Q11`) and failed runs (`M5-06`, `M5-08`). Deterministic `score_id` values allow revising and re-syncing judgments without duplicating Langfuse scores.
- **Verification:** Offline unit tests in `tests/test_score_comparison.py` verified zero LLM/retrieval imports, full cited-text and expected-answer display, pause/resume persistence, idempotent score uploads with `flush()`, and Markdown rendering with failed rows and `N/A` markers.

## Open Questions

1. The paid answering model.
2. Resolved in P18.2–P18.4: approved and implemented relevance ordering, hub trimming, `Skip` overflow policy, and separated `Evidence (JSON):` serialization in `investigator/evidence_budget.py` and `investigator/answering.py` (AD-024).
3. Resolved for M4 (P20.3): the user approved keeping `reasoning` disabled by default (`reasoning_enabled=false`, 512 output tokens) after live dual-method development verification produced `12/12` valid JSON responses with zero truncations. Revisit only if a paid/reasoning comparison is added in M5.
4. Resolved in P16.5: full 110-passage graph built and verified with `deepseek/deepseek-v3.2` (`extraction_output_tokens=6144`, `0.3393` credits).
5. How much do unsupported or misclassified relationships and duplicate entity names affect GraphRAG retrieval and answer quality compared with Ordinary RAG? The user approved continuing with the current extraction prompts. Revisit whether to add schema validation, stronger source-grounding checks, or alias resolution after observing the impact on the comparison.
