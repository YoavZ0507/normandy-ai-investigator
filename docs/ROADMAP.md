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
| P10 — Retrieval with TDD | P9 | Ranked source passages with stable IDs and scores, verified through separate Red/Green cycles | COMPLETED |
| P11 — LLM answering | P10 | Evidence-grounded structured answers from the selected language model | COMPLETED |
| P12 — Citation validation | P11 | Validated citation IDs, exact source passages, and explicit unsupported-information handling | COMPLETED |
| P13 — Querying pipeline and CLI | P12 | Interactive Ordinary RAG workflow with progress output and repeat/exit behavior | COMPLETED |
| P14 — Querying integration and evaluation preparation | P13 | End-to-end development-question checks and supporting passage IDs for the evaluation data | COMPLETED |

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

### P10 — Retrieval with TDD (M3-04, R03)
- [x] **10.1** Define the retrieval contract in `investigator/retrieval.py` and agree on the behavioral test sequence. The proposed interface receives a question, a loaded index, its ordered passages, and configurable Top-K. Return ranked passage records with stable IDs, original metadata, and similarity scores. The user approved three TDD cycles: normal ranked retrieval, invalid source mapping, and empty inputs or dependency failures.
- [x] **10.2** Develop the normal retrieval behavior with a Red test first and a separate Green implementation commit. Use controlled query embeddings and vector-search results to verify that positions map to the correct source passages in ranking order. Five initial Red tests failed as expected: question embedding, forwarding the query and Top-K, ranked passage mapping, similarity scores, and source metadata. All 103 previous unit tests still pass. Red commit recorded as `dd9d195`. Green 1 implemented: all five original Red tests passed, and the full offline suite passed (108/108). Green commit recorded as `5c4aa57`. Push pending.
- [x] **10.3** Develop additional approved boundary and error behaviors using separate Red/Green cycles. In particular, verify mismatched passage counts and invalid result positions so incorrect source evidence cannot be returned. Red 2: three new independent tests failed for the expected missing checks; all five earlier retrieval tests still pass. Red 2 commit recorded as `e083711`. Green 2 now passes all three original Red tests, and the full suite passes (111/111). Green 2 commit recorded as `573fe3e`. Push pending.
  - Red 3: added five independent tests for empty questions, empty indexes, empty search results, embedding errors, and search errors. Two test methods failed (four assertions including subcases), while the three other new tests and all eight previous retrieval tests passed. Red 3 committed as `67ddff4`. Green 3 now rejects empty questions and skips embedding and search for a matching empty index. All 13 retrieval tests passed, and the full suite passed (116/116). Green 3 committed as `e52fa55`. Push pending.
- [x] **10.4** Review the retrieval module, refactor if there is a useful opportunity, and verify it with the actual saved FAISS index and a development question. Preserve its TDD history and keep evaluation questions separate.
  - Refactored result mapping into `_resolve_matches()`; all 116 tests passed before and after, with no test changes. Refactor committed as `e939456`. Real-index integration passed all four checks in `integration_tests/test_retrieval.py`: Top-K ranking, matching stored metadata, exact source text, and supporting evidence for development question Q01. Top scores were 0.774750 and 0.763247. The complete unit suite passed (116/116). The TDD commits remain local pending push.

### P11 — LLM Answering (M3-04, M3-07)
- [x] **11.1** Choose the answering LLM and define the prompt and structured response contract. Consider local execution and the course API budget. Document the approved choice.
  - Free model selected: `nvidia/nemotron-3.5-super-vl:free`. Live transport verification passed. The approved structured response contract consists of an answer string and a citation ID array. See [MODELS.md](MODELS.md) and AD-012 in [ARCHITECTURE.md](ARCHITECTURE.md).
- [x] **11.2** Implement `investigator/llm_client.py` with bounded requests and clear errors. Verify request and response behavior using offline test doubles.
  - Implemented `generate(prompt, model)` using OpenRouter's chat-completions endpoint, with local API key configuration, a 512-token output limit, a 60-second request timeout, and validated text responses. All 14 client unit tests and all 130 project unit tests passed.
  - Live integration passed (1/1) using one successful request to the selected free model. The expected output was `BLUE`, the response matched, and the elapsed time was 1.43 seconds. Initial configuration and restricted-network errors were resolved. See [MODELS.md](MODELS.md) for the test command and results.
- [x] **11.3** Implement `investigator/answering.py` to construct prompts from the user's question, retrieved passages, and stable passage IDs, and parse answers and citation IDs. Verify that evaluation answers are excluded and that insufficient or conflicting evidence is expressed explicitly.
  - Implemented `build_prompt(question, passages)`. All seven offline tests passed, covering the original question, passage content, stable ID mapping, evidence instructions, JSON response format, empty passages, and empty questions. Evaluation-answer fields are excluded from serialized evidence.
  - Implemented `parse_response(response)`. Seven additional offline tests passed, including valid cited and uncited answers, invalid JSON, non-object JSON, missing fields, invalid answer values, and invalid citation lists. Malformed responses raise descriptive `ValueError` exceptions for the future querying CLI to handle.
  - Implemented `answer_question(question, passages, model)` and verified all six new orchestration tests using a mocked model request with the real prompt builder and parser. All 20 answering tests and all 150 project unit tests passed.
  - Live answering integration passed all three scenarios using the selected free model and synthetic evidence: supported answer with the correct citation, conflicting evidence with both citations, and missing information with no citations. All returned valid JSON. Three requests completed in 8.04 seconds. See [MODELS.md](MODELS.md) for individual results and the test command.

### P12 — Citation Validation (M3-06 through M3-08, R05)
- [x] **12.1** Implement `investigator/citations.py` to validate cited IDs against the retrieved saved passages. Derive displayed quotations and source URLs from stored passage text. Define handling of missing, invalid, and duplicate citation IDs.
  - Implemented `resolve_citations(citation_ids, passages)` to return original source text and URLs in citation order, remove duplicate IDs, reject unknown or unretrieved IDs with `ValueError`, and return no citations for an empty ID list.
- [x] **12.2** Verify successful citations, unknown IDs, unsupported answers, and exact source text using deterministic unit tests. Check that a citation outside the retrieved set cannot be displayed as evidence.
  - All seven citation tests and all 157 project unit tests passed. Full querying and CLI citation display verification remains in P13 and P14.

### P13 — Querying Pipeline and CLI (M3-05, M3-06, R01, R07)
- [x] **13.1** Implement `investigator/querying.py` to coordinate index loading, retrieval, answering, and citation validation in the required sequence. Verify behavior with controlled responses from the answering model.
  - Implemented `query` and verified retrieval, answer generation, citation resolution, structured results, progress output, and propagation of dependency failures.
- [x] **13.2** Provide an interactive CLI for Ordinary RAG, display the selected method and model, indicate retrieval and answering progress, and show the final answer with exact quotes, passage IDs, and source URLs. Support repeated questions and exit. Verify CLI behavior, errors, and logging.
  - Implemented `display_result` and `main`. All 16 querying unit tests passed, and all 173 project unit tests passed. Both CLI integration tests passed using saved synthetic FAISS evidence and mocked model HTTP responses. All 10 offline integration tests passed, including the existing FAISS and indexing pipeline tests. The actual Normandy index was also loaded successfully by the CLI, reusing 110 saved passages, and an exit-only smoke check passed.
  - CLI command: `.venv/bin/python -m investigator.querying`

### P14 — Querying Integration and Evaluation Preparation (M3-04 through M3-09, M1-08, R06)
- [x] **14.1** Run end-to-end integration checks using controlled model responses and development questions. Verify the complete answer-and-citation output and the handling of missing information.
  - Querying-only integration (`integration_tests/test_querying_modules.py`): four tests passed using a prepared FAISS index, fixed passage records, and mocked Ollama and OpenRouter HTTP responses. Verified the real module connections, correct citations and exact source display, missing evidence, malformed answers, and rejection of unretrieved citations.
  - Full-system integration (`integration_tests/test_system_pipeline.py`): passed with all 12 real source documents and all four development questions (Q01, Q04, Q07, Q12). A fresh temporary FAISS index was built from 110 passages matching the saved baseline, persisted, and reused by the interactive CLI. Deterministic embeddings selected predefined evidence, and controlled model answers exercised direct, multi-document, unclear/conflicting, and missing-information cases. Verified prompt evidence, exact citations, repeated questions, and exit. The original data directory was preserved.
  - Regression verification: all 173 unit tests and all 15 offline integration tests passed. No model API calls were made. Retrieval and answer quality with real models will be assessed in 14.2.
- [x] **14.2** Run the real Ordinary RAG workflow with development questions, observing the selected model's budget constraints. Verify retrieval, answering, citations, and a complete CLI interaction. Review all relevant tests and logs.
  - Added `scripts/check_live_querying.py`, an initial live smoke check for development question Q01 using the existing Normandy index and the selected free OpenRouter model. Reports the actual answer, resolved source evidence, PASS/FAIL, and elapsed time. Added provider response metadata, token usage, cost, timing, and failure logging to the LLM client. Five script tests and four additional diagnostic logging tests passed offline; all 182 unit tests and all 15 offline integration tests passed.
  - Live Q01 verification (December 21, 2026): the initial run reached the 512-token output limit and failed JSON parsing. With reasoning disabled, the same question, prompt length, model, and output limit produced the correct answer with two validated citations in 2.19 seconds. OpenRouter reported 63 completion tokens, zero reasoning tokens, and zero cost. See [MODELS.md](MODELS.md).
  - Live interactive CLI verification: Q04, Q07, and Q12 ran successfully in a single session using the saved index, and `exit` returned status 0. All three generated valid JSON and incurred zero reported cost. Q04 gave a correct answer but omitted one supporting citation; Q07 gave a qualified correct answer but retrieved only one source document, limiting conflict coverage. Q12 correctly reported missing information. Detailed findings, citations, token counts, and timings are recorded in [MODELS.md](MODELS.md). All 182 unit tests and 15 offline integration tests passed again. The final reasoning setting remains an open configuration question.
  - Live smoke-check command: `.venv/bin/python -m scripts.check_live_querying`
- [x] **14.3** Add supporting passage IDs to separate evaluation data for the eight held-out questions, using empty lists where no supporting passage exists. Keep reference answers and evidence IDs outside retrieval indexes and generation prompts. Verify all M3 requirements.
  - Saved the user's approved 13 supporting passage references in `data/evaluation/expected_answers.json`. Verified all eight original answers were preserved, every ID exists in the 110-passage index and resolves to the original document text and URL, and development and evaluation questions are disjoint. Q10 has no supporting IDs. Q11 includes contextual evidence of radio use, with the radio model still absent. Evaluation data is outside the indexing and answering paths. All nine M3 requirements are verified.

## Future Tasks

- [ ] Add a configurable reasoning on/off flag to the querying CLI and LLM client.
- [ ] Configure an appropriate output-token limit for each reasoning mode, accounting for both reasoning and response tokens. Choose the limits after testing response quality, latency, and token usage.
- [ ] Revisit the default reasoning setting with the user before finalizing the system. Compare both modes under controlled conditions and record the approved configuration in [ARCHITECTURE.md](ARCHITECTURE.md).

## Later Milestones

Ordinary RAG is complete. GraphRAG and the comparison of the two retrieval methods remain pending. Detailed instructions for M4 and M5 have not yet been received.
