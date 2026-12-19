# Agent Memory Attribution

Research code for studying **why** a long-term conversational memory system retrieves the memory it does, using an ACT-R-inspired retrieval model as a worked case.

Most memory evaluations report whether retrieval succeeded. This project asks a different question: when a system combines several signals (similarity, recency, repetition, emotional salience, speaker identity), which of them are responsible for the result, and can a benchmark category tell us?

> **Status: version 1 is frozen; version 2 is in progress.**
> Version 1 (this repository's original results) compares five retrieval conditions and ablates the activation model. Version 2 adds a matched dense + speaker-cue baseline, multi-seed runs, factorial manipulation of recency, repetition and salience, and independent annotation of gold labels. Version 2 items are listed under [Planned work](#planned-work) and are **not** implemented yet.

## Research background

Research completed by **Vaishnavi Gudimella** during the 2026 Undergraduate Summer Research Internship (USRI) at Western University, under the supervision of **Dr. Umair Rehman**.

---

## Summary of version 1 findings

All numbers are Recall@3 on the 64-probe primary benchmark, single frozen noise seed. See the paper for statistics and caveats.

| Finding | Result |
|---|---|
| Dense retrieval (C) and activation retrieval (E) tie overall | 54.7% each |
| They differ by probe category | C leads on lexical alignment (91.7% vs 75.0%); E leads on repetition (83.3% vs 50.0%) |
| Spreading activation drives E | Removing it: 54.7% to 10.9% |
| The speaker cue helps, mostly on person-conditioning probes | Removing it: 54.7% to 43.8% (p = 0.016) |
| Decay and salience modulation have no measurable effect on Recall@3 | Both ablations: 54.7% (unchanged) |
| E's repetition advantage survives removing reinforcement | 83.3% in this category either way |
| Hard type filtering (D) fails when write-time and query-time types disagree | 57.8% total-miss rate |

The main methodological point is the repetition result: a category-level gain appeared, but the mechanism the category was designed to test was not responsible for it.

---

## Retrieval conditions

| Condition | Description |
|---|---|
| A: Stateless | No memories retrieved |
| B: Full history | The whole store is returned |
| C: Dense | Vector similarity through ChromaDB |
| D: Typed | An LLM infers the query type; dense retrieval runs only over memories of that type |
| E: Activation | ACT-R-inspired activation score |

### Condition D

Memory types: `fact`, `preference`, `promise`, `conflict`, `emotional_state`, `relationship_update`, `narrative_event`. Filtering is hard, with no fallback, so a mismatch between write-time and query-time classification removes the correct memory from the candidate set.

### Condition E

```text
A_i = B_i + S_i + noise
```

- `B_i`: base-level activation from presentation history (frequency, recency, salience-modulated decay)
- `S_i`: spreading activation from the current utterance and the current speaker
- `noise`: Gaussian retrieval noise with standard deviation `NOISE_SIGMA` (below)
- memories below the retrieval threshold `TAU` are inaccessible for that retrieval

Condition E is ACT-R-inspired, not a full ACT-R implementation. The salience-modulated decay is an implementation choice of this project, not an equation from the psychology literature. `MAPPING_DECISIONS.md` records which parts are direct ACT-R forms, which are approximations, and which are extensions.

Default parameters (`activation/params.py`):

```text
D_BASE = 0.5
NOISE_SIGMA = 1.2
W_TOTAL = 11.0
W = {"utterance": 8.3877, "speaker": 2.6123}
TAU = 1.817
MIN_ELAPSED = 0.1
LAMBDA = 0.5
```

The cue weights and threshold were derived before benchmark evaluation, not tuned on probe performance. The derivation rules are in `MAPPING_DECISIONS.md`.

---

## Benchmark

### Primary corpus

- 49 conversational memories, 3 participants, 5 sessions, 64 probes
- Constructed for this study
- Probe categories: lexical alignment, paraphrase, person conditioning, recency, repetition, emotional salience

Some of these properties cannot be separated in coherent multi-session dialogue. Cases where they co-occur are documented in `MAPPING_DECISIONS.md`, and they are the motivation for the planned factorial work.

### Synthetic corpus

`benchmark/corpus_synthetic.json` enlarges the store for the scaling experiment while keeping the original probes and gold memories fixed. Store size and speaker count grow together, so the scaling result confounds the two.

### Probes

`benchmark/probes.json` holds the queries, gold memories, distractors, participant information and prediction metadata.

### LoCoMo transfer

`benchmark/locomo/` holds an attempt to apply the same probe-construction method to LoCoMo conversation conv-44. Few candidate probes passed screening, which is reported as a finding about the method's transfer, not as a retrieval result. This material comes from an external dataset with its own license; see [Data sources](#data-sources).

---

## Data sources

`benchmark/locomo/` contains material derived from the LoCoMo dataset
(Maharana et al., 2024; https://github.com/snap-research/locomo;
arXiv:2402.17753), which is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(non-commercial use only). We use conversation conv-44 only. We
reformatted it into our memory structure and wrote our own probe
candidates and review notes. Those files are modified and remain under
CC BY-NC 4.0. All other files in this repository are our own work and
are covered by this repository's own license.

Citation:

> Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., and Fang, Y.
> "Evaluating Very Long-Term Conversational Memory of LLM Agents."
> arXiv:2402.17753, 2024 (ACL 2024).

---

## Memory representation

Exchanges are stored in ChromaDB as:

```text
Participant: ...
Lumen: ...
```

(`Lumen` is the agent in the stored conversations.) Each memory carries metadata:

```text
speaker, session_id, timestamp, type, salience, importance, presentation_log
```

`presentation_log` records when a memory was presented and feeds base-level activation in Condition E. The seven memory types are defined in `schema.py`.

## Labelling

Type, salience and importance are assigned by an LLM through OpenRouter (`openai/gpt-4o`, temperature `0.0`). The labelling pipeline is kept separate from the benchmark and retrieval code, and `tests/test_label_blindness.py` checks that it does not import or reference the benchmark. Repeat-labelling agreement is in `results/LABEL_CONSISTENCY.md`.

These labels, and the gold memories for each probe, were produced within the project. They have not yet been validated by independent annotators (see [Planned work](#planned-work)).

---

## Repository structure

```text
.
├── activation/        base_level.py, derive_weights.py, params.py, spreading.py
├── analysis/          figures.py, metrics.py, stats.py, report_*.py
├── benchmark/         corpus_primary.json, corpus_synthetic.json, probes.json, locomo/
├── experiments/       run_*.py, decompose_activation.py, derive_tau.py,
│                      generate_synthetic.py, measure_homogeneity.py, records.py
├── retrievers/        activation.py, dense.py, typed.py, full_history.py, stateless.py, base.py
├── results/           raw/, figures/, *.md result notes
├── tests/             test_c_frozen.py, test_label_blindness.py
├── labelling.py, load_corpus.py, memory.py, run_labelling.py, schema.py
├── MAPPING_DECISIONS.md
├── PREDICTIONS.md
├── test_results.csv
└── requirements.txt
```

---

## Setup

Python 3.10 was used.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

API-dependent steps (labelling, Condition D query-time type inference) need an OpenRouter key in a `.env` file at the repository root. Do not commit it.

```text
OPENROUTER_API_KEY=your_key_here
```

Check that it loads without printing it:

```bash
python -c "from dotenv import load_dotenv; import os; load_dotenv(); print(bool(os.getenv('OPENROUTER_API_KEY')))"
```

---

## Reproducing the analysis

Saved outputs are in `results/raw/`. The analysis scripts read them and do not rerun retrieval.

```bash
python analysis/report_level1.py        # five-condition comparison
python analysis/report_ablations.py     # component ablations of Condition E
python analysis/report_sensitivity.py   # parameter sensitivity
python analysis/report_scaling.py       # store-size scaling
python analysis/stats.py                # paired statistical comparisons
python analysis/figures.py              # figures to results/figures/ (PDF and PNG)
```

## Running the experiments

```bash
python load_corpus.py                           # rebuilds the Chroma store; runs labelling by default
python experiments/run_level1.py                # all five conditions on the primary probes
python experiments/run_ablations.py             # remove one Condition E component at a time
python experiments/run_sensitivity.py           # lambda, noise_sigma, d_base, w_total, tau
python experiments/run_scaling.py               # store sizes 49, 100, 200, 350, 515
python experiments/run_embedder_robustness.py
python experiments/run_label_consistency.py
```

`load_corpus.py` can overwrite stored metadata. Do not run it against a frozen store unless you intend to rebuild it.

Raw records are JSONL files under `results/raw/` with probe ID, condition, gold memory and rank, ranked memory IDs, scores, distractor-at-1, seed, parameters and Git commit. Some experiments add inferred type, store size, speaker count, latency, prompt size and estimated cost.

## Tests

```bash
python tests/test_c_frozen.py          # Condition C against saved diagnostics in test_results.csv
python tests/test_label_blindness.py   # labelling pipeline does not reference the benchmark
```

---

## Frozen predictions and decisions

- `PREDICTIONS.md`: predictions committed before the relevant experiments ran (expected behavior of A to E, embedder robustness, scaling, falsification criteria). The paper reports where they were wrong.
- `MAPPING_DECISIONS.md`: time unit, presentation-history rules, speaker conditioning, cue-weight and threshold derivation, probe construction, and cases where factors could not be isolated.

The following files are the version 1 experimental record and are kept unchanged. Changes to them would invalidate the reported results; add new outputs under new paths instead.

```text
benchmark/probes.json
PREDICTIONS.md
MAPPING_DECISIONS.md
test_results.csv
results/raw/
results/LABEL_CONSISTENCY.md
results/EMBEDDER_ROBUSTNESS.md
results/LEVEL1_LEVEL.md
```

Rebuilding the Chroma store or rerunning labelling can change labels and therefore results.

---

## Reproducibility

Deterministic given the same stored data and environment, except for:

- LLM metadata labelling
- Condition D query-time type inference
- external model or API changes
- embedding-library and ChromaDB versions

Condition E uses **one fixed noise seed** in all version 1 experiments. Retrieval noise (`NOISE_SIGMA = 1.2`) is as large as the cue terms, so single-run results, especially the repetition gain and the scaling trend, should be read as one draw, not as expected values. Dependency versions are pinned in `requirements.txt`.

---

## Limitations of version 1

- Small, synthetic primary corpus (49 memories; 5 to 12 probes per category), so most category differences are not statistically significant.
- Single noise seed. No confidence intervals over noise.
- Condition C uses L2 distance and Condition E uses cosine similarity, so C vs E differences may partly reflect the metric.
- No dense + speaker-cue baseline, so the contribution of the ACT-R machinery beyond similarity plus a contextual cue is not established.
- Recency, repetition, salience and speaker identity co-occur in the probes; the decay and salience null results may reflect benchmark insensitivity, not inert mechanisms.
- The "reinforcement" ablation strips stored presentation history. Online reinforcement during evaluation is disabled in all conditions. How reinforcement histories were constructed affects how the repetition result should be read (see `MAPPING_DECISIONS.md`).
- Gold memories and salience labels were produced within the project and not independently validated.
- Condition D uses hard filtering with no fallback, which is a deliberately weak comparison.
- The scaling experiment grows memory count and speaker count together, and its range is limited to 49 to 515 memories.
- This evaluates retrieval only, not generated responses or user experience.

## Planned work

Version 2 will address the limitations above. None of this is implemented in the current repository.

1. **Matched baseline:** dense retrieval plus a speaker bonus, with the same embedder and the same metric as Condition E.
2. **Multiple seeds:** repeat Condition E over many noise seeds and report means with confidence intervals; rerun scaling with fixed per-memory noise.
3. **Factorial manipulation:** build probes or presentation histories that vary recency, repetition and salience independently.
4. **Independent annotation:** two annotators on a subset of gold labels and salience ratings, with agreement statistics, and headline metrics rerun on validated gold only.
5. **Clarify the reinforcement ablation** and document exactly what was removed.

Finally, the results will be added alongside Version 1 results instead of replacing them.

## Versioning

Treat any change to retrieval rankings, metadata generation, parameters, randomization or benchmark construction as a change to the results, not as refactoring. Keep version 1 outputs intact (for example, tag the current commit `v1-original-results`) and write version 2 outputs to new paths.
