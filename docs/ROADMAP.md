# M1 — The Normandy Campaign, June–August 1944

Research question — Who commanded each unit, which formation did it report to, and what did it do during the battle at the time under investigation?
Requirement IDs refer to the M1 instructions. File names and the division of work are proposed design choices.

## Part 1 — Development Phases

| Phase | Dependency | Deliverable and Exit Criteria | Status |
|---|---|---|---|
| P1 — Research scope | — | Approved scope distinguishing command, subordination, and participation | COMPLETED |
| P2 — Exa collection | P1 | 8–12 short documents with sources and verified cross-document relationships | COMPLETED |
| P3 — Evaluation questions | P2 | 8 categorized questions with expected answers and separate development questions | IN_PROGRESS |
| P4 — Validation | P3 | A fixed collection and verification of each question against it | NOT_STARTED |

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
- [ ] **3.3** Separate datasets (M1-09, M1-10). Prepare different questions in `data/development/`. Verify that they do not overlap with evaluation questions. Only the documents directory may feed the search indexes. Keep expected answers outside model prompts.

### P4 — Validation
- [ ] **4.1** Review question categories (M1-05). Check against the entire collection that a direct question can be answered from one document, a multi-document question requires combining sources, and any missing or conflicting information is correctly classified. Revise and recheck if a source changes the classification.
- [ ] **4.2** Freeze the collection (M1-11). Store a list of IDs and versions in `data/manifest.json`. Before each comparison, verify that both methods use exactly the same texts.

## Later Milestones

Assign stable passage IDs during M3 (M1-07). After M3, add supporting passage IDs to questions (M1-08). An empty list is allowed when no supporting passage exists. Index and graph construction are outside the scope of M1.
