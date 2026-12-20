# Roadmap — The Normandy Campaign, June–August 1944

Research question — Who commanded each unit, which formation did it report to, and what did it do during the battle at the time under investigation?
Requirement IDs refer to the assignment milestones. File names and the division of work are proposed design choices.

## Part 1 — Development Phases

| Phase | Dependency | Deliverable and Exit Criteria | Status |
|---|---|---|---|
| P1 — Research scope | — | Approved scope distinguishing command, subordination, and participation | COMPLETED |
| P2 — Exa collection | P1 | 8–12 short documents with sources and verified cross-document relationships | COMPLETED |
| P3 — Evaluation questions | P2 | 8 categorized questions with expected answers and separate development questions | COMPLETED |
| P4 — Validation | P3 | A fixed collection and verification of each question against it | COMPLETED |
| P5 — Hybrid chunking with TDD | P4 | Tested, reusable chunking function and authentic Red/Green/Refactor history | COMPLETED |
| P6 — Local embeddings | P5 | Ollama adapter returning one valid vector per passage | COMPLETED |
| P7 — Vector index | P6 | Normalized exact FAISS retrieval, persistence, and reload verified | COMPLETED |
| P8 — Indexing pipeline | P7 | Reusable document-to-index orchestration with local persistence and logging | COMPLETED |
| P9 — Integration verification | P8 | All 12 documents indexed, reload reuses the index, and passage mapping verified | COMPLETED |

## Part 2 — Implementation Steps

Each step depends on the preceding step. Mark a step complete after verifying and reviewing its deliverable.

### P1 — Research Scope
- [x] **1.1** Define the topic and scope (M1-01). The user approved the research focus and time period. Participation in the same battle does not establish subordination. Check actual overlap in step 2.3.

### P2 — Exa Collection
- [x] **2.1** Find sources (M1-02, T01). Use Exa to find command-structure documents and battle reports covering the same operations. Verify that full text is available and that a unit can be linked across two sources. Use free access only.
  - Nine Exa searches completed successfully, returning 72 candidates with unique IDs, including sources on D-Day, Cherbourg, Goodwood, and Mortain.
- [x] **2.2** Store documents locally (M1-02, M1-03). Store the text of 8–12 short documents in `data/documents/`, along with a stable ID, title, source URL, and retrieval date. Load them without network access and verify that IDs are unique and remain stable when records are reordered.
  - Stored 12 documents (3 on command structure and 9 on battle operations), totaling 17,041 words. All JSON files loaded locally. Required fields, IDs, and URLs were verified, and all texts matched the Exa cache.
- [x] **2.3** Cross-check evidence (M1-01). Record commanders, units, superior formations, operations, dates, and source document IDs in `data/coverage.md`. Check dates and alternative names. If there are insufficient relationships for two multi-document questions, return to source collection.
  - The evidence map was saved in `data/coverage.md`. Verified 12 document IDs, time-dependent relationships, and three multi-document retrieval paths. Documented alternative names, differences in detail, and garbled characters in part of the Cobra source.

### P3 — Evaluation Questions
- [x] **3.1** Write questions (M1-04). Store eight questions with IDs in `data/evaluation/questions.json`, two from each category — direct, multi-document, partial or conflicting information, and missing answers. Verify the count per category.
  - Stored 8 evaluation questions and 4 development questions in separate question files, without answers or evidence references.
- [x] **3.2** Write expected answers (M1-06). Store an expected answer for each evaluation question in a separate evaluation file, linked by question_id only. State what cannot be established. Verify every claim against its source and document disagreements.
  - Stored 8 expected answers in `data/evaluation/expected_answers.json`, linked by question_id only. Checked them against the local collection and explicitly stated unsupported details.
- [x] **3.3** Separate datasets (M1-09, M1-10). Prepare different questions in `data/development/`. Verify that they do not overlap with evaluation questions. Only the documents directory may feed the search indexes. Keep expected answers outside model prompts.
  - Verified 8 evaluation questions, 4 distinct development questions, 8 matching expected-answer IDs, and 12 source-only JSON documents. Recorded dataset isolation rules in AGENTS.md. Verify runtime isolation when indexing and answer generation are implemented.

### P4 — Validation
- [x] **4.1** Review question categories (M1-05). Check against the entire collection that a direct question can be answered from one document, a multi-document question requires combining sources, and any missing or conflicting information is correctly classified. Revise and recheck if a source changes the classification.
  - Verified all eight questions and expected answers against the 12 stored documents. All four categories contain two valid questions. Recorded the classification review in the local requirements tracker.
- [x] **4.2** Freeze the collection (M1-11). Use Git to preserve the collection. The 12 local document files match commit `6941dbc` byte for byte. Before each comparison, verify that both retrieval methods use this same collection.

### P5 — Hybrid Chunking with TDD (M2, M3-01)
- [x] **5.1** Define the indexing data flow, initial chunking contract, and TDD behavior sequence. The `chunk_document(document, chunk_size=250, overlap=40)` function in `investigator/chunking.py` receives a document record and returns ordered passage records with stable document-prefixed IDs, exact source text, and source metadata. Count whitespace-delimited words. Group adjacent paragraphs within the limit, split oversized paragraphs, use up to the specified overlap, preserve Markdown table rows together when feasible, and reject invalid size or overlap values. Blank text produces no passages. The three initial TDD behaviors are paragraph grouping and metadata, oversized paragraphs with overlap, and invalid parameters. See `docs/ARCHITECTURE.md` for approved decisions.
- [x] **5.2** Red 1 (M2-02, M2-03). Create the callable placeholder and three independently named tests for the normal case: paragraph grouping with exact text, stable sequential IDs, and source metadata. Use no overlap in the initial fixture. Run the tests and verify assertion failures caused by missing behavior. Commit the failing test separately before proceeding.
  - All three offline normal-case tests were run and failed with assertions because the placeholder returned an empty list. Red commit recorded as `b3cc8e1`. Pushed to origin/main.
- [x] **5.3** Green 1 (M2-04). Implement the minimum paragraph grouping, passage IDs, and source metadata needed to pass the first test. Run all tests and commit the passing implementation.
  - Green 1 implementation now passes the three existing chunking tests and both collection tests (5/5). Green commit recorded as `8c2b9a1`. Pushed to origin/main.
- [x] **5.4** Red 2. Add separate tests for splitting a paragraph larger than the word limit, preserving the configured overlap inside a long paragraph, and preserving overlap across paragraph boundaries when the next paragraph fits. Run them and commit the expected behavioral failures.
  - All three new tests failed with expected assertion failures. All five previously passing tests still pass. Red 2 commit recorded as `5398f0e`. Pushed to origin/main.
- [x] **5.5** Green 2. Implement the required splitting and overlap. Run all tests and commit the passing implementation.
  - Green 2 passes all eight unit tests. Also verified size limits, full word coverage, exact source text, and overlap in 100 synthetic cases. Green 2 commit recorded as `b42774a`. Pushed to origin/main.
- [x] **5.6** Red 3. Add separate tests for invalid chunk sizes, invalid overlap values, blank documents, and preserving complete Markdown table rows. Run the tests and commit the expected behavioral failures.
  - Added six test methods. Four methods failed with six assertion failures, including parameter subcases. The two blank-document tests and all eight earlier tests passed. Red 3 commit recorded as `d172793`, including a note about the two passing blank-document tests. Pushed to origin/main.
- [x] **5.7** Green 3. Implement parameter validation and preserve complete table rows while splitting an oversized table. Run all tests and commit the passing implementation.
  - Green 3 passed all 14 unit tests without modifying the Red 3 tests. Additional synthetic text and table/overlap checks passed. Green 3 commit recorded as `006b03d`. Pushed to origin/main.
- [x] **5.8** Refactor (M2-05). Identify a real readability or duplication issue and improve it without changing behavior. Run all tests and commit the refactoring. This step may be performed earlier after a Green step if a concrete refactoring opportunity is identified.
  - Separated parameter validation, boundary detection, and text splitting from passage record construction. All 14 tests passed before and after the change. Compared the complete outputs of 36 configurations of the saved collection and 100 synthetic cases against Green 3; all were identical. Refactor commit recorded as `f89733f`. Pushed to origin/main.
- [x] **5.9** Verify remaining chunking rules and TDD history (M2-06 through M2-09, M1-07). Cover empty documents, table grouping, exact source text, and stable IDs with individually named tests as needed using further genuine TDD cycles for missing behavior. Use fixed local fixtures. Verify all unit tests run offline and all required Red/Green/Refactor commits are pushed.
  - Verified 14 offline passing tests and all seven separate TDD commits on origin/main. The test command will be included in program help in step 8.2, and actual use of the function will be verified during pipeline integration.

### P6 — Local Embeddings (M3-02)
- [x] **6.1** Implement the Ollama embedding adapter in `investigator/embeddings.py`.
  - [x] **6.1a** Implement shared `_request_embeddings()` using local HTTP requests, bounded timeouts, and response validation. Eight isolated request tests passed, including error paths. The full offline suite passed (22/22).
  - [x] **6.1b** Implement `embed_passages()` with the document prefix and verify formatted input and output order. Four offline passage tests passed (format, order, empty input, and original text preservation). The full suite passed (26/26).
  - [x] **6.1c** Implement `embed_query()` with the question-answering prefix and verify that it returns a single vector. Three offline tests passed for formatting, the single-vector result, and rejecting empty questions. Full suite: 29/29.
- [x] **6.2** Verify the installed model using a small local smoke test. Check one finite vector per input, consistent dimensions (expected 768), and compatible query/document encoding. Log model, input count, duration, and errors.
  - The real integration test in `integration_tests/test_ollama_embeddings.py` passed all three checks on local Ollama. Three vectors had 768 dimensions. Relevant passage cosine similarity: 0.835090; unrelated passage: 0.539122. Passage batch: 1.07s; query: 0.02s. Run separately with `python3 -m integration_tests.test_ollama_embeddings -v`.

### P7 — Vector Index (M3-03, M3-04)
- [x] **7.1** Implement exact cosine search in `investigator/vector_index.py` using normalized vectors and FAISS `IndexFlatIP`.
  - [x] **7.1a** Implement `build_index()` and verify index type, vector count, dimensions, normalization, order, input preservation, and invalid inputs. All 10 new tests passed with real FAISS, and the full suite passed (39/39). Installed the pinned dependencies from `requirements.txt` in the ignored `.venv/` environment.
  - [x] **7.1b** Implement `search()` and verify cosine scores, result ordering, and Top-K bounds using known vectors. Ten search tests passed, including invalid query vectors and Top-K values, unchanged query input, and an empty index. Full offline suite: 49/49.
- [x] **7.2** Save and reload the FAISS index.
  - [x] **7.2a** Implement `save_index()` using native FAISS persistence. Verify file creation, missing directories, readable output, unchanged contents, and preserving a previous index after a failed write. Five tests passed. Full suite: 54/54.
  - [x] **7.2b** Implement `load_index()`. Verify file existence, index type, dimensions, vector count, contents, and handling of a corrupt file with standalone native FAISS fixtures. Eight unit tests passed. Full offline suite: 62/62.
  - [x] **7.2c** Perform the separate vector-index integration test. Build, search, save, reload, and search again using the public module functions. Verify identical results and scores. Validate the loaded index against its passage count and expected embedding dimension in P8.
    - Three standalone integration tests passed in `integration_tests/test_vector_index.py`. Search rankings and scores before and after reload were identical: positions 2, 1, 0 with similarities 1.0, 0.6, and 0.0. All 62 unit tests also passed. Run with `.venv/bin/python -m integration_tests.test_vector_index -v`.

### P8 — Indexing Pipeline (M3-01 through M3-04, M2-01)
- [x] **8.1** Implement the orchestration in `investigator/indexing.py`. Accept configurable document and output locations, chunk size, overlap, and the selected model configuration.
  - [x] **8.1a** Implement `load_documents()`. Read JSON source files in deterministic filename order, validate required nonempty string fields and unique document IDs, and handle directory and JSON errors. Eleven offline tests passed. Full suite: 73/73.
  - [x] **8.1b** Implement `_build_pipeline()` to call `chunk_document()`, the embedding adapter, and the vector index in order. Verify ordering and metadata with controlled embedding responses. Six pipeline tests passed with real chunking and FAISS and mocked embeddings. Verified matching counts, ordering, and clean handling of empty passages and embedding failures. Full offline suite: 79/79.
  - [x] **8.1c** Implement `_load_pipeline()` and `build_or_load_index()` to manage persistence, validation, and reuse as specified in step 8.2. Sixteen additional offline tests passed. They verify compatible reload, no repeated embedding calls, configuration mismatch detection, explicit rebuild, missing artifact handling, and restoration of previous artifacts after a failed write. Full suite: 95/95.
- [x] **8.2** Complete the runnable indexing workflow.
  - [x] **8.2a** Persist `data/passages.json` and `data/vector_index.faiss` together. Verified reuse of saved embeddings, configuration and passage-count validation, failure recovery, and logging.
  - [x] **8.2b** Provide an explicit indexing CLI entry point and document its usage, including the offline test command in program help (M2-07). Eight CLI unit tests passed and the real --help command was verified. Full offline suite: 103/103. Run the indexing CLI with `.venv/bin/python -m investigator.indexing`.

### P9 — Integration Verification (M3-01 through M3-04)
- [x] **9.0** Verify the complete indexing workflow with mocked Ollama HTTP responses before indexing the real corpus. Five integration checks passed: ordered source passages, formatted embedding inputs, persisted artifacts, reload without embedding requests, and retrieval of the expected original passage with correct cosine scores. Run with `.venv/bin/python -m integration_tests.test_indexing_pipeline -v`. The 103 offline unit tests also passed.
- [x] **9.1** Build the index for the fixed 12-document Normandy collection. Verify exact source text, stable unique passage IDs, one finite vector per passage, and valid vector-to-passage mapping.
  - The real CLI indexed 12 documents into 110 passages and 110 normalized 768-dimensional vectors in 7.11s (reported by the CLI). Independently verified uniqueness, exact source substrings, complete word coverage, the 250-word limit, and the 40-word overlap limit. Two short preceding passages were entirely included in their subsequent overlapping passage; no words were lost.
- [x] **9.2** Restart the indexing entry point and verify it loads the existing index without embedding the documents again. Run a small search using a development question, and verify that returned passage IDs resolve to the saved original text. Run all offline unit tests and review the deliverables.
  - Reload verified on the real corpus: Action LOADED, 110 passages, 110 vectors, no embedding request, and an elapsed time displayed as 0.00s. The subsequent real retrieval check used development question Q01 only. Top-5 search returned five exact source passages. The first two contained the VII Corps commander and ranked at 0.7748 and 0.7632. Query embedding took 0.98s. All 103 offline unit tests passed.

## Later Milestones

The remaining M3 work is Querying: retrieval for user questions, LLM answering, CLI output, unsupported-answer handling, citation validation, and evidence IDs for evaluation questions (M3-04 through M3-09, M1-08). The user deferred the answering LLM choice and other Querying decisions until after indexing. GraphRAG construction remains outside the current scope.
