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

### Category-by-Category Breakdown

1. **Direct Questions (`Q02`, `Q03`) — Ordinary RAG wins (`2/2` correct & supported vs. `0/2` full correct in GraphRAG):**
   - **What happened:** Ordinary RAG retrieved the exact target passage (`doc_a93c234a396b_p004` for `Q02`, `doc_03cebd2570ab_p004` for `Q03`) directly via vector similarity, answering accurately and citing the exact text in half the time (`4.26s`–`6.38s`).
   - **Why GraphRAG failed:** High-degree hub entities (`Caen`, `Operation Charnwood`, `Battle Of Mortain`) produced broad introductory and contextual relationships (`Allies -> Operation Charnwood`, `Battle Of Mortain -> August 1944`) that consumed nearly the entire 2,000-token evidence allowance (`1,983/2,000` in `Q02`, `1,994/2,000` in `Q03`) with background passages (`p001`–`p003`, `p009`) before reaching `p004`. In `Q02`, this led the answering model to omit the 59th Division and duplicate the 3rd Canadian Division (`not supported`); in `Q03`, the model faithfully reported that the objective was missing from its supplied passages (`incorrect` against the corpus, though faithful to cited `p001`/`p002`).

2. **Multi-Document Questions (`Q05`, `Q06`) — Neither method achieved a fully grounded two-document answer:**
   - **`Q05` (contrasting failure modes):** Ordinary RAG returned the correct chain of command from `doc_5ed8eb60733e_p002` (`correct`), **but never retrieved or cited the D-Day timeline document (`doc_89c504b60ae7`)**. Because `p002` never mentions Sainte-Mère-Église, the model bridged the regiment from parametric memory (`not supported`), illustrating why inspecting the full cited text is essential. GraphRAG did the exact inverse: its graph edges (`505th Parachute Infantry Regiment -> Sainte-Mère-Église`) retrieved `doc_89c504b60ae7_p002` and identified the 505th PIR / 82nd Airborne, but cross-document entity aliasing (`82nd Airborne` vs. `82d Airborne Division`; `505th Parachute Infantry Regiment` vs. `505th Parachute Infantry`) broke the link to `doc_5ed8eb60733e_p002`, pulling the 101st Airborne table (`p004`) instead. GraphRAG refused to guess (`partly correct` / `supported`).
   - **`Q06` (shared 2-hop gap):** Both methods located General Maczek (1st Polish Armored Division) in `doc_e4bcc1951453_p002` (`1/3` commanders, `partly correct` / `supported`) but missed General Crerar (First Canadian Army) and Guy Simonds (2nd Canadian Corps) in `doc_05a0e6031d15_p005`. Because `"Canadian"` does not appear in the question, single-step retrieval in both methods matched the generic terms `"army"`, `"corps"`, and `"chain of command"` to the US order-of-battle tables instead of traversing a second hop from the Polish division to the Canadian corps and army.

3. **Unclear or Conflicting Questions (`Q08`, `Q09`) — Clear GraphRAG win on `Q09`; shared generation failure on `Q08`:**
   - **`Q09` (strongest GraphRAG advantage):** Ordinary RAG failed completely (`incorrect`) because the single relevant line (`| 12. SS Panzer-Division | Fritz Witt puis Kurt Meyer | Acon |` in `doc_93f09c5ed238_p005`) was buried inside a dense multi-unit German order-of-battle table and used the French connector `"puis"` rather than `"succeeded"`; passage-level embedding dilution caused Top-5 search to retrieve neighboring chunks (`p006`, `p007`) instead. During graph construction, extraction converted that table row into explicit `COMMANDS` and `SUCCEEDED` edges linking `12. SS Panzer-Division`, `Fritz Witt`, and `Kurt Meyer`, allowing GraphRAG to retrieve `p005` directly, name **Kurt Meyer**, and accurately state that the exact date is absent (`correct` / `supported`).
   - **`Q08` (generation failure, not retrieval):** Both methods retrieved `doc_05a0e6031d15_p008`, which discusses the controversy over Montgomery's intentions and the territorial objectives around Caen. Both answers repeated the claim that the offensives were intended to tie down German armor, but omitted the documented disagreement. Both judgments were `partly correct` / `not supported`. This illustrates that relevant evidence can be retrieved successfully while the answering model still omits important qualifications.

4. **Missing-information questions (`Q10`, `Q11`) — Both methods correctly acknowledged missing information (`2/2` each):**
   - **`Q10`:** Neither method found a fuel-consumption figure for the Panzer Lehr Division on the first day of Operation Cobra, and both explicitly acknowledged that the information was absent.
   - **`Q11`:** Both methods identified contextual information about artillery observers using radios and needing batteries, but correctly explained that the radio model was unspecified. Neither method supplied an unsupported citation for the missing fact.

### When Each Method Helps and Where Each Fails

| Dimension | Ordinary RAG | GraphRAG |
|---|---|---|
| Direct questions | Found the relevant passages for Q02 and Q03. | Broad graph relationships displaced the relevant passages under the evidence limit. |
| Multi-document questions | Q05 answer was factually correct but the cited passage did not establish the complete link; Q06 was partial. | Retrieved a useful relationship for Q05 but missed the supporting command table; Q06 was partial. |
| Unclear or conflicting information | Missed the relevant command-succession table in Q09; omitted the controversy in Q08. | Recovered the command-succession fact in Q09; omitted the same controversy in Q08. |
| Missing information | Correctly acknowledged the missing facts in Q10 and Q11. | Correctly acknowledged the missing facts in Q10 and Q11. |
| Operational cost | Faster queries and inexpensive local index construction. | Additional keyword extraction during queries and external entity/relationship extraction during indexing. |

### Four Key Conclusions

1. **Ordinary RAG is the stronger default on this small, focused corpus:** It achieved higher full-answer accuracy (`5/8` vs. `3/8`), ran `2.1x` faster per query (`5.65s` vs. `11.76s`), used `37%` fewer tokens per query (`1,852.5` vs. `2,939.5`), and required `7.11s` / `$0.00` to index compared with `1,480.67s` / `$0.3393` for GraphRAG.
2. **GraphRAG's real value appears on structured facts buried in dense or cross-lingual text:** On `Q09`, extracting explicit `COMMANDS`/`SUCCEEDED` edges during indexing recovered a fact inside a crowded table (`puis` → `SUCCEEDED`) that passage-level vector search missed completely.
3. **Under a tight 2,000-token evidence budget, GraphRAG faces two structural bottlenecks:** High-degree hub entities (`Caen`, `Battle Of Mortain`) crowd out specific answer passages (`Q02`, `Q03`), while unmerged entity aliases (`82nd` vs. `82d`) and single-step retrieval block clean multi-document traversal (`Q05`, `Q06`).
4. **Reading the cited text is mandatory and separates retrieval failures from generation failures:** Inspecting full quotes exposed an ungrounded parametric bridge in `Q05` Ordinary RAG (right answer, unsupported citation) and a shared generation-only failure in `Q08` (right passage retrieved, controversy omitted).

### Future Architectural Improvements

1. **Entity resolution and alias canonicalization at index time (`Q05`):** Normalize and merge variant military unit and commander names (`82d` → `82nd`, `PIR` → `Parachute Infantry Regiment`) before persisting the graph so battle accounts and order-of-battle tables link to the same canonical node.
2. **Query-focused reranking with hub dampening (`Q02`, `Q03`):** Combine candidate passages from vector and graph retrieval and rerank them against the question—penalizing high-degree generic hub edges (analogous to IDF weighting)—before filling the 2,000-token evidence budget.
3. **Iterative multi-hop retrieval and groundedness verification (`Q05`, `Q06`, `Q08`):** Use two-step query decomposition so intermediate entities discovered in hop 1 (`1st Polish Armored Division` → `2nd Canadian Corps`) trigger a targeted second retrieval hop, and pair answering with a faithfulness check or controlled reasoning budget to preserve explicit historical controversies and block ungrounded claims.
