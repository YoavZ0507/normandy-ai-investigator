# Ordinary RAG vs. GraphRAG — M5 Comparison Report

## Experimental Conditions

- **Run tag:** `20261223-140036`
- **Langfuse dataset:** `normandy-evaluation-8` (https://cloud.langfuse.com)
- **Shared answering and keyword model:** `nvidia/nemotron-3.5-super-vl:free` (`reasoning=false`)
- **Shared evidence budget:** `2000` tokens using `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`
- **Retrieval settings:** `top_k=5`, `chunk_top_k=5`, conversation history disabled (`False`), application/LLM caches disabled (`enable_llm_cache=False`)
- **Langfuse Ordinary RAG run:** `m5-ordinary-20261223-140036`
- **Langfuse GraphRAG run:** `m5-graph-20261223-140036`

## Query Comparison Results (16 Runs)

One row per `(question, method)` measured end-to-end from retrieval through final answer generation (including GraphRAG keyword-extraction LLM calls). Unavailable measurements are marked `N/A`.

| Question | Category | Method | Status | Answer Correctness | Citation Support | Elapsed (s) | LLM Calls | Input / Output / Total Tokens | Cost (credits) | Notes |
|---|---|---|---|---|---|---:|---:|---|---:|---|
| Q02 | direct | Ordinary RAG | OK | correct | supported | 6.38 | 1 | 1,650 / 51 / 1,701 | 0.000000 | Named all three divisions accurately; cited passage p004 explicitly lists all three. |
| Q02 | direct | GraphRAG | OK | partly correct | not supported | 11.18 | 2 | 2,818 / 117 / 2,935 | 0.000000 | Missed 59th Division and duplicated 3rd Canadian because retrieval missed p004; p009 does not support three divisions. |
| Q03 | direct | Ordinary RAG | OK | correct | supported | 4.26 | 1 | 1,847 / 82 / 1,929 | 0.000000 | Accurate objective; cited passage p004 states capture Mortain, seize Avranches, and cut off Pattons tankers in Brittany. |
| Q03 | direct | GraphRAG | OK | incorrect | supported | 8.25 | 2 | 2,839 / 151 / 2,990 | 0.000000 | Retrieval missed p004 (budget filled by intro p001/p002); wrong vs corpus though faithful to cited p001/p002. |
| Q05 | multi_document | Ordinary RAG | OK | correct | not supported | 6.95 | 1 | 1,787 / 110 / 1,897 | 0.000000 | Correct chain of command, but p002 never mentions Sainte-Mere-Eglise; retrieval missed doc_89c504b60ae7 (ungrounded bridge). |
| Q05 | multi_document | GraphRAG | OK | partly correct | supported | 12.08 | 2 | 2,849 / 292 / 3,141 | 0.000000 | Found 505th PIR/82nd Airborne in doc_89c504b60ae7_p002, but retrieved 101st table (p004) instead of 82nd table (p002); faithful to citations. |
| Q06 | multi_document | Ordinary RAG | OK | partly correct | supported | 5.75 | 1 | 1,781 / 113 / 1,894 | 0.000000 | Identified General Maczek (1/3 commanders); missed First Canadian Army/2nd Corps link in doc_05a0e6031d15_p005; cited p002/p003 support claims. |
| Q06 | multi_document | GraphRAG | OK | partly correct | supported | 16.22 | 2 | 2,808 / 132 / 2,940 | 0.000000 | Identified General Maczek (1/3 commanders); global edges pulled US First Army instead of Canadian Army/Corps; p002 supports Maczek. |
| Q08 | unclear_conflicting | Ordinary RAG | OK | partly correct | not supported | 7.17 | 1 | 1,708 / 93 / 1,801 | 0.000000 | Stated Montgomerys tie-down aim but omitted territorial objectives and Eisenhower controversy explicitly described in cited p008. |
| Q08 | unclear_conflicting | GraphRAG | OK | partly correct | not supported | 11.78 | 2 | 2,665 / 105 / 2,770 | 0.000000 | One-sided answer: presented Montgomerys disputed claim as settled fact while omitting controversy/Eisenhower criticism in cited p008. |
| Q09 | unclear_conflicting | Ordinary RAG | OK | incorrect | no citations (n/a) | 6.44 | 1 | 1,891 / 41 / 1,932 | 0.000000 | Retrieval missed table p005 (retrieved p006/p007 instead), so failed to name Kurt Meyer; correctly avoided guessing. |
| Q09 | unclear_conflicting | GraphRAG | OK | correct | supported | 12.48 | 2 | 2,785 / 115 / 2,900 | 0.000000 | GraphRAG win: COMMANDS/SUCCEEDED edges located dense table p005 (Fritz Witt puis Kurt Meyer) and rightly noted date is absent. |
| Q10 | missing | Ordinary RAG | OK | correct | no citations (n/a) | 5.63 | 1 | 1,849 / 25 / 1,874 | 0.000000 | Correctly explained fuel consumption is absent from the evidence with zero hallucinations and no spurious citations. |
| Q10 | missing | GraphRAG | OK | correct | no citations (n/a) | 10.98 | 2 | 2,837 / 66 / 2,903 | 0.000000 | Correctly explained fuel consumption is absent from the evidence with zero hallucinations and no spurious citations. |
| Q11 | missing | Ordinary RAG | OK | correct | no citations (n/a) | 2.63 | 1 | 1,734 / 58 / 1,792 | 0.000000 | Correctly noted radios and batteries are mentioned without specifying a model; returned empty citations appropriately. |
| Q11 | missing | GraphRAG | OK | correct | no citations (n/a) | 11.10 | 2 | 2,828 / 109 / 2,937 | 0.000000 | Correctly noted radioed artillery fire and battery need without a radio model; returned empty citations appropriately. |

## Method Summary

| Method | Runs OK / Total | Correct | Partly Correct | Incorrect | Citations Supported | Citations Not Supported | No Citations (N/A) | Avg Elapsed (s) | Avg Tokens / Query | Total Query Cost (credits) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary RAG | 8/8 | 5 | 2 | 1 | 3 | 2 | 3 | 5.65 | 1852.5 | 0.000000 |
| GraphRAG | 8/8 | 3 | 4 | 1 | 4 | 2 | 2 | 11.76 | 2939.5 | 0.000000 |

## Indexing Measurements (Recorded Separately)

Corpus indexing was executed once from the fixed 12-document Normandy collection (`110` passages) and persisted to disk; query runs above reused these saved artifacts without rebuilding.

| Method | Docs | Passages | Build Elapsed (s) | Embedding Model | Extraction LLM | LLM Calls (ok/total) | Input / Output / Total Tokens | Indexing Cost (credits) | Reload Elapsed (s) |
|---|---:|---:|---:|---|---|---:|---|---:|---:|
| Ordinary RAG | 12 | 110 | 7.11 | `Ollama embeddinggemma-2:270m (local, 768d)` | None | 0/0 | 0 / 0 / 0 | 0.000000 | 0.01 |
| GraphRAG | 12 | 110 | 1480.67 | `Ollama embeddinggemma-2:270m (local, 768d)` | `deepseek/deepseek-v3.2` | 292/295 | 907,925 / 259,478 / 1,167,403 | 0.339304 | 0.35 |

## Comparative Analysis and Failure Modes

_Pending P25 category-level analysis._
