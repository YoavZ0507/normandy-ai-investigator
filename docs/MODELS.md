# Answering Model Registry

This document tracks the answering models selected for development and evaluation of the Normandy Campaign investigator. Both retrieval methods should use the same model and settings during a comparison.

| Tier | Model ID | Provider | Input price | Output price | Status |
|---|---|---|---|---|---|
| Free | `nvidia/nemotron-3.5-super-vl:free` | OpenRouter / NVIDIA | $0 per 1M tokens | $0 per 1M tokens | Selected; transport and answering verified |
| Paid | TBD | TBD | TBD | TBD | Selection pending |

## Free Model

- **Purpose:** Development and initial testing of evidence-grounded answering.
- **Selection rationale:** Document understanding, reasoning across retrieved passages, and support for JSON-schema structured responses.
- **Context window:** 1,000,000 tokens.
- **Source:** [OpenRouter model documentation](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free).
- **Live transport verification (December 20, 2026):** The integration test in `integration_tests/test_llm_client.py` passed. One successful chat-completions request returned the expected text `BLUE`, with an elapsed time of 1.43 seconds. The estimated token cost was $0. Initial attempts encountered a missing key and a restricted-network connection error; the configured key and approved network access resolved them.
- **Test command:** `.venv/bin/python -m integration_tests.test_llm_client -v`
- **Live answering verification (December 20, 2026):** All three integration tests passed using separate synthetic evidence fixtures. Each request returned valid JSON. Total duration was 8.04 seconds, with an estimated token cost of $0.

| Scenario | Observed result | Citation IDs | Elapsed |
|---|---|---|---|
| Supported answer | Correctly identified Colonel Rowan as commander of Task Group Indigo. | `synthetic_001_p001` | 2.22s |
| Conflicting evidence | Explicitly identified the disagreement between Colonel Rowan and Colonel Morgan. | `synthetic_001_p001`, `synthetic_003_p001` | 2.85s |
| Missing information | Explained that the supplied passages did not contain the establishment date. | None | 2.96s |

- **Answering test command:** `.venv/bin/python -m integration_tests.test_answering -v`

### Real Normandy Workflow — December 21, 2026

Development question Q01 was run with the saved Normandy index, Top-K set to five, the same 8,084-character prompt, and a 512-token output limit. The first run used the model's default reasoning configuration and failed JSON parsing after reaching the output limit. The second run explicitly disabled reasoning. Both requests had a reported cost of zero credits.

| Setting | Input tokens | Output tokens | Reasoning tokens | Finish reason | OpenRouter time | End-to-end time | Result |
|---|---:|---:|---:|---|---:|---:|---|
| Default reasoning | 2,132 | 512 | Not recorded | `length` | 6.09s | 7.08s | FAIL: invalid JSON |
| Reasoning disabled | 2,132 | 63 | 0 | `stop` | 2.10s | 2.19s | PASS: correct answer and two validated citations |

- **Answer:** Maj. Gen. J. Lawton “Lightning Joe” Collins.
- **Validated passage IDs:** `doc_bd9131230a06_p002`, `doc_5ed8eb60733e_p002`.
- **Trial configuration:** Reasoning is disabled for the current smoke-test attempt. The permanent reasoning setting remains pending the user's independent run and review. Both retrieval methods must use equivalent answering settings during comparison.
- **Command:** `.venv/bin/python -m scripts.check_live_querying`

### Live Interactive CLI — December 21, 2026

Ran Q04, Q07, and Q12 in a single interactive CLI session after the successful Q01 smoke check. The saved 110-passage index was loaded once. Settings were the free NVIDIA model, Top-K 5, reasoning disabled, maximum output 512 tokens, and the real local Ollama embedding model. All three requests returned HTTP 200, `finish_reason=stop`, valid JSON, zero reasoning tokens, and zero reported cost.

| Development question | Answer assessment | Citation assessment | Input tokens | Output tokens | OpenRouter time | Query time |
|---|---|---|---:|---:|---:|---:|
| Q04 — Multi-document | Correctly identified Maj. Gen. Ira T. Wyche. | One valid citation (`doc_5ed8eb60733e_p002`); missing the retrieved supporting passage linking the 314th Regiment to the 79th Division (`doc_bd9131230a06_p003`). Partial evidence coverage. | 2,328 | 39 | 1.33s | 1.42s |
| Q07 — Unclear/conflicting | Correctly explained that the northern half of Caen was captured and German forces retained industrial suburbs across the Orne. | Two valid citations from the same account (`doc_a93c234a396b_p001`, `doc_a93c234a396b_p010`). The five retrieved passages were from that account, excluding the Canadian account's broad wording, so cross-document conflict coverage was incomplete. | 1,646 | 87 | 2.35s | 2.40s |
| Q12 — Missing | Correctly explained that the number of naval shells could not be established from the supplied passages. | Empty citation list, as expected. | 2,058 | 42 | 1.20s | 1.24s |

- **Retrieval diagnostics:** A second local retrieval check confirmed both Q04 supporting passages appeared in the Top-5 (ranks 3 and 5). For Q07, all Top-5 passages belonged to the same source document. This distinguishes incomplete citation selection in Q04 from limited source coverage in Q07.
- **Session:** All three queries completed, and `exit` ended the interactive session with exit status 0. The three requests consumed 6,032 input tokens and 168 output tokens with a total reported cost of zero credits.
- **Conclusion:** Live transport, retrieval, answering, citation resolution, and CLI interaction are verified on the development questions. The two evidence-coverage limitations should be considered when comparing Ordinary RAG with GraphRAG. These development results are preliminary and independent of the held-out evaluation.

## Paid Model

- **Purpose:** To be determined when the paid model is selected.
- **Selection criteria:** Evidence-grounded answer quality, citation accuracy, structured response support, reliability, and cost.
- **Budget:** Record input and output pricing and obtain approval for any paid experiment before running it.
