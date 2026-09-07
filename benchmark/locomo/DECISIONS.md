# LoCoMo External-Validation Decisions

**Project:** Memory Architectures for Socially Continuous LLM Agents  
**Study:** External-corpus Level 1 validation  
**Version:** 1.0  
**Date:** 29 July 2026  
**Freeze tag:** `locomo-decisions-frozen`

## 1. Purpose

The LoCoMo experiment tests whether selected retrieval behaviours from the primary benchmark can also be evaluated on longitudinal dialogue that was not authored for this project.

The external validation focuses on:

- person-conditioning;
- lexical controls.

LoCoMo is used only as a source of longitudinal conversations. Its original question-answering, event-summarisation, and dialogue-generation tasks are not reproduced.

The experiment does not test repetition or reinforcement.

## 2. Source

- **Dataset:** LoCoMo
- **Source repository:** `https://github.com/snap-research/locomo`
- **Source file:** `data/locomo10.json`
- **Local untouched copy:** `benchmark/locomo/locomo10.json`
- **SHA-256:** `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`

The raw file is stored unchanged. Any processed corpus is written to a separate file.

The LoCoMo conversations were generated through an LLM-based pipeline grounded in personas and temporal event graphs and were subsequently reviewed and edited by human annotators. They are independently constructed relative to the present project, but they are not naturally occurring human dialogue.

## 3. Development and evaluation material

`conv-26` is treated as development material because it was previously inspected and used in exploratory MiniLM and BGE analyses.

The primary external-validation store uses `conv-44`.

`conv-44` is treated as a selected external case study rather than a random sample of all LoCoMo conversations. It was chosen before the final retrieval implementation and was not selected according to Condition D or E results.

Both speakers in `conv-44` share one memory store.

Memories from other LoCoMo conversations are not included in the primary run.

## 4. Memory representation

One LoCoMo speaker turn is stored as one memory.

Memories are not manually combined into multi-turn blocks.

Each memory retains:

- conversation ID;
- speaker;
- session index;
- dialogue ID;
- original text;
- image caption when present;
- one presentation at the write session.

For image-sharing turns, the stored text is:

`<original text> [Image: <original caption>]`

Image URLs and image-search metadata are excluded.

The same stored text is supplied to Conditions C, D, and E.

## 5. Time and presentation history

The time unit is the LoCoMo session index.

A memory written in session `s` receives:

`presentation_log = [float(s)]`

All evaluation queries occur after the final conversation session:

`current_time = final_session_index + 1.0`

Every memory receives only its original write presentation.

Later callbacks or restatements are stored as new memory IDs rather than additional presentations of the original memory.

Consequently, the LoCoMo experiment does not test reinforcement. Condition E's base-level term primarily represents recency in this corpus.

## 6. Store composition

The processed store contains every usable speaker turn in `conv-44`, not only probe golds and distractors.

The store excludes:

- LoCoMo QA questions and answers;
- QA evidence annotations;
- session summaries;
- event summaries;
- generated observations;
- benchmark probes.

Turns are excluded only when they are empty, malformed, or contain neither usable text nor an image caption.

## 7. Person-conditioning probes

A person-conditioning probe requires:

- a query speaker;
- a gold memory belonging to that speaker;
- a wrong-speaker lure;
- a neutral query that both memories plausibly answer;
- compatible answer types;
- no speaker name in the query;
- no wording that identifies only the gold.

The query, gold, lure, and query speaker are fixed before screening.

A screened query is not rewritten after its result is observed.

### Competitiveness screening

Candidates are screened using the same frozen Condition C implementation as the primary experiment.

A candidate passes when the designated wrong-speaker lure appears in Condition C's top five results over the complete `conv-44` store:

`lure_rank_C <= 5`

The lure does not need to outrank the gold.

All tested candidates, including failed candidates, are retained in the construction audit.

Conditions D and E are not used during candidate selection.

Because Condition C is used to verify semantic competition, its expected difficulty on the retained person-conditioning probes is partly induced by construction. Condition C results on this set are therefore interpreted descriptively.

Predictions for Conditions D and E are recorded before either condition is run.

## 8. Lexical controls

Lexical controls are selected structurally and are not screened using Condition C.

A lexical-control probe requires:

- a distinctive term or phrase in the gold;
- a query containing that cue;
- at least one related distractor without the cue;
- one clearly correct gold.

These probes verify that the processed store and retrieval pipeline work under straightforward lexical alignment.

## 9. Retrieval conditions

The same five conditions as the primary experiment are used:

- A: stateless;
- B: full history;
- C: frozen dense semantic retrieval;
- D: typed/schema retrieval;
- E: ACT-R-inspired relational activation retrieval.

The implementations and fixed hyperparameters are inherited from the frozen primary configuration.

Corpus-dependent Condition E values, including cue weights and retrieval threshold, are recomputed using the same derivation procedures as the primary experiment and without consulting LoCoMo probe outcomes.

Rank is the cross-condition evaluation currency. Raw scores from different retrieval architectures are not compared directly.

## 10. Metrics

The experiment reports:

- Recall@1;
- Recall@3;
- MRR;
- total-miss rate;
- gold rank;
- designated-lure rank;
- distractor-at-rank-1 rate.

B's storage position is not treated as a relevance rank.

Results are reported overall and separately for person-conditioning and lexical-control probes.

## 11. Interpretation limits

This experiment can test whether the benchmark methodology and selected retrieval behaviours transfer to one independently constructed longitudinal conversation.

It does not establish:

- generalisation across all LoCoMo conversations;
- generalisation to natural human dialogue;
- repetition or reinforcement effects;
- unbiased average retrieval performance on LoCoMo;
- universal superiority of Condition E;
- improvements in generated responses.

## 12. Change control

After this document is tagged:

- `conv-44` is not replaced according to results;
- the one-turn memory unit is not changed;
- the image-caption policy is not changed;
- the top-five screening rule is not changed;
- failed candidates remain documented;
- screened queries are not rewritten;
- Conditions D and E are not used to select probes.

Source or implementation errors may be corrected through a documented commit and rerun.

## 13. Deviations

No deviations recorded at the time of freezing.