# Agent Memory Architecture

Research code for evaluating different memory retrieval strategies for long-term conversational agents.

## Research Background and Affiliation

This repository contains research completed by **Vaishnavi Gudimella** during the **2026 Undergraduate Summer Research Internship (USRI)** at **Western University**.

The project was conducted under the supervision of **Dr. Umair Rehman**.

The project compares five memory conditions ranging from no memory to an ACT-R-inspired activation model. The main goal is to study when simple semantic retrieval is sufficient, when structured retrieval fails, and whether additional signals such as repetition, recency, salience, and speaker identity help recover the correct conversational memory.

The repository contains the benchmark corpus, retrieval implementations, experiment runners, statistical analysis, figures, frozen predictions, and intermediate research decisions used during the project.

---

## Overview

Long-running conversational agents may accumulate many memories across different sessions and users. A retrieval system therefore has to decide which memories should become available again when a new message arrives.

Dense semantic retrieval is a common solution, but semantic similarity alone does not represent several properties that may matter for conversational memory:

- how recently something was encountered
- how often it has been encountered
- whether it was emotionally salient
- which person it belongs to
- whether it remains accessible over time

This project compares several retrieval architectures under the same benchmark.

---

## Retrieval Conditions

### Condition A — Stateless

No previous memories are retrieved.

This provides the lower-memory baseline.

### Condition B — Full History

The entire memory store is returned.

This provides complete memory availability but becomes increasingly expensive as the store grows.

### Condition C — Dense Retrieval

Memories are ranked using vector similarity through ChromaDB.

This is the primary semantic-retrieval baseline.

### Condition D — Typed Retrieval

An LLM first infers the type of the current query. Dense retrieval is then performed only over memories with the inferred type.

The memory types are:

- `fact`
- `preference`
- `promise`
- `conflict`
- `emotional_state`
- `relationship_update`
- `narrative_event`

Because this condition uses hard categorical filtering, a mismatch between write-time and query-time type classification can remove the correct memory from the candidate set entirely.

### Condition E — Activation Retrieval

Condition E uses an ACT-R-inspired activation score:

```text
A_i = B_i + S_i + noise
```

where:

- `B_i` is base-level activation from presentation history
- `S_i` is spreading activation from the current utterance and speaker cue
- `noise` adds retrieval variability

Memories can also fall below a retrieval threshold and become inaccessible for that retrieval.

Condition E therefore uses:

- presentation frequency
- presentation recency
- salience-modulated decay
- semantic similarity
- speaker identity
- activation noise
- a retrieval threshold

The implementation is inspired by ACT-R rather than intended as a complete reimplementation of ACT-R.

---

## Repository Structure

```text
.
├── activation/
│   ├── base_level.py
│   ├── derive_weights.py
│   ├── params.py
│   └── spreading.py
├── analysis/
│   ├── figures.py
│   ├── metrics.py
│   ├── report_ablations.py
│   ├── report_level1.py
│   ├── report_scaling.py
│   ├── report_sensitivity.py
│   └── stats.py
├── benchmark/
│   ├── corpus_primary.json
│   ├── corpus_synthetic.json
│   ├── probes.json
│   └── locomo/
├── experiments/
│   ├── decompose_activation.py
│   ├── derive_tau.py
│   ├── generate_synthetic.py
│   ├── measure_homogeneity.py
│   ├── records.py
│   ├── run_ablations.py
│   ├── run_embedder_robustness.py
│   ├── run_label_consistency.py
│   ├── run_level1.py
│   ├── run_scaling.py
│   └── run_sensitivity.py
├── retrievers/
│   ├── activation.py
│   ├── base.py
│   ├── dense.py
│   ├── full_history.py
│   ├── stateless.py
│   └── typed.py
├── results/
│   ├── raw/
│   ├── figures/
│   ├── EMBEDDER_ROBUSTNESS.md
│   ├── LABEL_CONSISTENCY.md
│   └── LEVEL1_LEVEL.md
├── tests/
│   ├── test_c_frozen.py
│   └── test_label_blindness.py
├── labelling.py
├── load_corpus.py
├── memory.py
├── run_labelling.py
├── schema.py
├── MAPPING_DECISIONS.md
├── PREDICTIONS.md
├── test_results.csv
└── requirements.txt
```

---

## Benchmark

### Primary Corpus

The primary benchmark contains:

- 49 conversational memories
- 3 participants
- 5 sessions
- 64 retrieval probes

The corpus was constructed specifically for this study.

The benchmark includes probes targeting:

- lexical match
- paraphrase
- person conditioning
- recency
- repetition
- emotional salience

Some of these properties cannot be perfectly isolated in coherent multi-session dialogue. These cases are documented in `MAPPING_DECISIONS.md`.

### Synthetic Corpus

`benchmark/corpus_synthetic.json` is used by the scaling experiment to increase the size of the shared memory store while leaving the original benchmark probes and gold memories fixed.

### Probe Set

`benchmark/probes.json` contains the benchmark queries, gold memories, distractors, participant information, and prediction metadata used by the main experiments.

---

## Memory Representation

Conversation exchanges are stored in ChromaDB in the form:

```text
Participant: ...
Lumen: ...
```

Each memory also stores metadata including:

```text
speaker
session_id
timestamp
type
salience
importance
presentation_log
```

The seven memory types are defined in `schema.py`.

`presentation_log` records when a memory was presented and is used by Condition E when calculating base-level activation.

---

## Labelling

Memory metadata is assigned using an LLM through OpenRouter.

The labelling pass predicts:

- memory type
- salience
- importance

The configured model is:

```text
openai/gpt-4o
```

with temperature:

```text
0.0
```

The labelling pipeline is kept separate from the benchmark and retrieval code. `tests/test_label_blindness.py` checks that the labelling pipeline does not reach the benchmark through repository-local imports or benchmark file references.

Repeated labelling consistency is documented in:

```text
results/LABEL_CONSISTENCY.md
```

---

## Condition E Parameters

The default Condition E parameters are stored in:

```text
activation/params.py
```

Current values are:

```text
D_BASE = 0.5
NOISE_SIGMA = 1.2
W_TOTAL = 11.0

W = {
    "utterance": 8.3877,
    "speaker": 2.6123
}

TAU = 1.817
MIN_ELAPSED = 0.1
LAMBDA = 0.5
```

The cue weights and retrieval threshold were derived before benchmark evaluation rather than selected from probe performance.

The derivation rules are documented in:

```text
MAPPING_DECISIONS.md
```

---

## Installation

Python 3.10 was used for the project.

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the environment:

```bash
python -m pip check
```

---

## Environment Variables

API-dependent experiments require an OpenRouter API key.

Create a `.env` file in the repository root:

```text
OPENROUTER_API_KEY=your_key_here
```

Do not commit `.env`.

You can verify that the key loads without printing it:

```bash
python -c "from dotenv import load_dotenv; import os; load_dotenv(); print(bool(os.getenv('OPENROUTER_API_KEY')))"
```

---

## Reproducing the Analysis

The saved experiment outputs are stored in:

```text
results/raw/
```

The analysis scripts read these saved records and do not require the retrieval experiments to be rerun.

### Level 1

```bash
python analysis/report_level1.py
```

### Ablations

```bash
python analysis/report_ablations.py
```

### Sensitivity

```bash
python analysis/report_sensitivity.py
```

### Scaling

```bash
python analysis/report_scaling.py
```

### Statistical Comparisons

```bash
python analysis/stats.py
```

### Figures

```bash
python analysis/figures.py
```

Figures are written to:

```text
results/figures/
```

as both PDF and PNG files.

---

## Running the Experiments

Some experiment stages require OpenRouter access.

### Load the Primary Corpus

```bash
python load_corpus.py
```

This rebuilds the Chroma collection and, by default, runs the labelling pass.

Because rebuilding the collection can overwrite stored metadata, this should not be run against a frozen experimental store unless the intent is to reconstruct it.

### Main Benchmark

```bash
python experiments/run_level1.py
```

This evaluates all five retrieval conditions across the primary probe set.

Raw output is written to:

```text
results/raw/level1.jsonl
```

### Ablations

```bash
python experiments/run_ablations.py
```

This removes individual components from Condition E to test how much each component contributes to retrieval performance.

### Sensitivity Analysis

```bash
python experiments/run_sensitivity.py
```

The sensitivity analysis varies:

- `lambda`
- `noise_sigma`
- `d_base`
- `w_total`
- `tau`

### Scaling

```bash
python experiments/run_scaling.py
```

The memory store is evaluated at:

```text
49
100
200
350
515
```

memories.

The scaling experiment records both retrieval performance and operational measurements such as:

- retrieval latency
- approximate prompt size
- approximate token count
- estimated prompt cost

### Embedder Robustness

```bash
python experiments/run_embedder_robustness.py
```

This checks whether the dense-retrieval diagnostic result depends on the embedding model or distance metric.

Results are documented in:

```text
results/EMBEDDER_ROBUSTNESS.md
```

### Label Consistency

```bash
python experiments/run_label_consistency.py
```

This repeats the metadata-labelling process across independent API calls.

Results are documented in:

```text
results/LABEL_CONSISTENCY.md
```

---

## Tests

### Frozen Dense-Retrieval Test

```bash
python tests/test_c_frozen.py
```

This compares Condition C against the saved diagnostic results in:

```text
test_results.csv
```

The purpose is to catch changes to the frozen dense-retrieval behaviour.

### Labelling Blindness Test

```bash
python tests/test_label_blindness.py
```

This checks the repository-local import graph of the labelling pipeline and verifies that it does not reference the benchmark.

---

## Experimental Records

Experiment runners write JSONL files under:

```text
results/raw/
```

Records contain fields such as:

```text
probe ID
condition
gold memory
gold rank
ranked memory IDs
scores
distractor-at-1
seed
experiment parameters
Git commit
```

Some experiments add fields such as:

```text
inferred type
store size
speaker count
retrieval latency
prompt size
estimated cost
```

The analysis scripts read these records rather than rerunning retrieval.

---

## Frozen Predictions and Research Decisions

### PREDICTIONS.md

`PREDICTIONS.md` contains predictions made before the relevant experiments were run, including:

- expected behaviour of Conditions A–E
- embedder robustness predictions
- scaling predictions
- falsification criteria

### MAPPING_DECISIONS.md

`MAPPING_DECISIONS.md` documents methodological decisions including:

- experimental time unit
- presentation-history rules
- speaker conditioning
- cue-weight derivation
- threshold derivation
- probe construction
- cases where benchmark properties could not be cleanly isolated

These files are retained as part of the experimental record.

---

## Result Notes

Short notes accompanying the saved outputs are stored in `results/`.

### LEVEL1_LEVEL.md

Notes from the first complete benchmark run.

### LABEL_CONSISTENCY.md

Agreement results for repeated LLM metadata labelling.

### EMBEDDER_ROBUSTNESS.md

Comparison of the dense-retrieval diagnostic result across embedding models and distance metrics.

---

## Reproducibility

Some parts of the project are deterministic given the same stored data and software environment, while API-dependent components can vary across runs.

Sources of variation include:

- LLM metadata labelling
- Condition D query-time type inference
- external model or API changes
- embedding-library versions
- ChromaDB version differences

Condition E uses a fixed random seed in the benchmark experiments so activation noise is reproducible within the same environment.

Dependency versions are pinned in:

```text
requirements.txt
```

---

## Files to Preserve

The following files are part of the frozen experimental record and should not be casually overwritten:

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

The existing Chroma store may also contain labels used by the original runs:

```text
chroma_store/
```

Rebuilding collections or rerunning labelling can change this state.

---

## Limitations

This is a controlled retrieval benchmark rather than a complete deployed conversational memory system.

Important limitations include:

- the primary corpus is small
- some benchmark properties co-occur rather than being perfectly isolated
- the memory taxonomy contains ambiguous boundaries
- LLM-generated metadata is not perfectly deterministic
- Condition E is ACT-R-inspired rather than a full cognitive-model implementation
- scaling results apply only to the evaluated range

The goal is to compare retrieval components under controlled conditions rather than claim a universally optimal memory architecture.

---

## Research Status

The repository contains the original experiment outputs and supporting analysis used for the research project.

Changes that affect retrieval rankings, metadata generation, parameter values, randomization, or benchmark construction can change the experimental results and should be treated separately from cosmetic refactoring.
