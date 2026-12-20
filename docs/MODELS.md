# Answering Model Registry

This document tracks the answering models selected for development and evaluation of the Normandy Campaign investigator. Both retrieval methods should use the same model and settings during a comparison.

| Tier | Model ID | Provider | Input price | Output price | Status |
|---|---|---|---|---|---|
| Free | `nvidia/nemotron-3.5-super-vl:free` | OpenRouter / NVIDIA | $0 per 1M tokens | $0 per 1M tokens | Selected; live transport verified |
| Paid | TBD | TBD | TBD | TBD | Selection pending |

## Free Model

- **Purpose:** Development and initial testing of evidence-grounded answering.
- **Selection rationale:** Document understanding, reasoning across retrieved passages, and support for JSON-schema structured responses.
- **Context window:** 1,000,000 tokens.
- **Source:** [OpenRouter model documentation](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free).
- **Live verification (December 20, 2026):** The integration test in `integration_tests/test_llm_client.py` passed. One successful chat-completions request returned the expected text `BLUE`, with an elapsed time of 1.43 seconds. The estimated token cost was $0. Initial attempts encountered a missing key and a restricted-network connection error; the configured key and approved network access resolved them. Evidence-grounded JSON responses remain to be verified during answering development.
- **Test command:** `.venv/bin/python -m integration_tests.test_llm_client -v`

## Paid Model

- **Purpose:** To be determined when the paid model is selected.
- **Selection criteria:** Evidence-grounded answer quality, citation accuracy, structured response support, reliability, and cost.
- **Budget:** Record input and output pricing and obtain approval for any paid experiment before running it.
