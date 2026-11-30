# Dataset

Source passages come from the public training split of **Name That LLM**
(Yao Yan, Martyna Plomecka, Ashley Oldacre, Kaggle, 2026).
https://www.kaggle.com/competitions/name-that-llm/data

Original prose and derivative data are **CC BY-SA 4.0**:
https://creativecommons.org/licenses/by-sa/4.0/
This data license is separate from the code license.

Each JSONL record contains the original passage, model and prompt IDs, the
source text (outer whitespace trimmed), a preselected qualifier replacement,
the edited sentence and its edit family.

## Full-paper study

[`cases-80.jsonl`](cases-80.jsonl) contains 80 distinct prompt IDs. We excluded
all 40 previous study topics and the 11 earlier gate-pilot topics listed below.
We screened remaining training passages for local qualifier changes, reviewed
the proposed edits in context, and kept one passage per prompt. The frozen set
includes 40 modality, 29 frequency or quantifier, and 11 precision edits, from
17 source-model labels. Passages span 47–262 words by whitespace count.

Earlier gate-pilot prompt IDs were `p001`, `p007`, `p009`, `p013`, `p014`,
`p015`, `p018`, `p022`, `p026`, `p029`, and `p098`.

- Kaggle `train.csv` SHA-256 `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`.
- Frozen `cases-80.jsonl` SHA-256 `12b1e36cb1daab5237c7253f8bf90654aaaaea30252ae0c22ecbd6c0c27cf387`.

The two planned contrasts are rewritten minus bare and rewritten minus
checklist, for each of four judges. Curation and contrast selection precede
the new judgments. The earlier study informed the choice of the checklist.
Labels reflect single-assistant screening of what each passage commits to.
The challenge set is purposive, with one passage per distinct prompt ID.
The source and the altered candidates are experimental text.

## Previous study

[`cases.jsonl`](cases.jsonl) contains the original 40 topics underlying
[`study-40`](../results/study-40). The earlier design included a word-diff arm
along with the bare, rewritten and checklist arms.
