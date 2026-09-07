import json
import os
import statistics
from collections import Counter

import krippendorff

from labelling import label_memory, LABELER_MODEL, LABELER_TEMPERATURE
from memory import get_or_create_collection
from schema import MEMORY_TYPES

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_ROOT, "results", "label_consistency.json")

N_RUNS = 3
CORPUS = "primary"

def collect(corpus_name=CORPUS, n_runs=N_RUNS):
    col = get_or_create_collection(corpus_name)
    stored = col.get(include=["documents", "metadatas"])

    runs = {mid: [] for mid in stored["ids"]}
    for run_i in range(n_runs):
        for mid, doc, meta in zip(stored["ids"], stored["documents"],
                                  stored["metadatas"]):
            labels = label_memory(doc, meta["speaker"])
            runs[mid].append(labels)
        print(f"  run {run_i + 1}/{n_runs} complete")
    return runs


def type_alpha(runs):
    # Krippendorff's alpha, nominal, three raters
    type_index = {t: i for i, t in enumerate(MEMORY_TYPES)}
    ids = sorted(runs)
    matrix = [[type_index[runs[mid][r]["type"]] for mid in ids]
              for r in range(N_RUNS)]
    return krippendorff.alpha(reliability_data=matrix,
                              level_of_measurement="nominal")

def continuous_stats(runs, field):
    # Alpha (interval) plus mean absolute deviation across runs
    ids = sorted(runs)
    matrix = [[runs[mid][r][field] for mid in ids] for r in range(N_RUNS)]
    alpha = krippendorff.alpha(reliability_data=matrix,
                               level_of_measurement="interval")

    devs = []
    for mid in ids:
        vals = [runs[mid][r][field] for r in range(N_RUNS)]
        m = statistics.mean(vals)
        devs.append(statistics.mean(abs(v - m) for v in vals))

    exact = sum(1 for mid in ids
                if len({runs[mid][r][field] for r in range(N_RUNS)}) == 1)

    return {
        "alpha": alpha,
        "mean_abs_deviation": statistics.mean(devs),
        "max_abs_deviation": max(devs),
        "exact_agreement": exact / len(ids),
    }

def type_agreement(runs):
    ids = sorted(runs)
    unanimous = sum(1 for mid in ids
                    if len({runs[mid][r]["type"] for r in range(N_RUNS)}) == 1)
    disagreements = Counter()
    for mid in ids:
        types = tuple(sorted({runs[mid][r]["type"] for r in range(N_RUNS)}))
        if len(types) > 1:
            disagreements[types] += 1
    return {
        "unanimous": unanimous / len(ids),
        "n_unanimous": unanimous,
        "n_total": len(ids),
        "disagreement_pairs": [
            {"types": list(t), "count": c}
            for t, c in disagreements.most_common()
        ],
    }

def interpret(a):
    if a is None:
        return "not computed"
    if a >= 0.80:
        return "acceptable"
    if a >= 0.67:
        return "tentative"
    return "below conventional thresholds"

def run():
    print(f"Labelling {CORPUS} {N_RUNS} times with {LABELER_MODEL} "
          f"at temperature {LABELER_TEMPERATURE}")
    runs = collect()

    t_alpha = type_alpha(runs)
    t_agree = type_agreement(runs)
    sal = continuous_stats(runs, "salience")
    imp = continuous_stats(runs, "importance")

    result = {
        "corpus": CORPUS,
        "n_runs": N_RUNS,
        "n_memories": len(runs),
        "model": LABELER_MODEL,
        "temperature": LABELER_TEMPERATURE,
        "type": {"alpha": t_alpha, **t_agree},
        "salience": sal,
        "importance": imp,
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)

    print()
    print("=" * 70)
    print(f"LABEL CONSISTENCY — {len(runs)} memories, {N_RUNS} runs")
    print("=" * 70)
    print(f"type        alpha {t_alpha:.3f}  ({interpret(t_alpha)})")
    print(f"            unanimous on {t_agree['n_unanimous']}/"
          f"{t_agree['n_total']} memories "
          f"({100 * t_agree['unanimous']:.1f}%)")
    if t_agree["disagreement_pairs"]:
        print("            most common disagreements:")
        for d in t_agree["disagreement_pairs"][:5]:
            print(f"              {' / '.join(d['types'])}  ×{d['count']}")

    for name, s in (("salience", sal), ("importance", imp)):
        print(f"{name:11} alpha {s['alpha']:.3f}  ({interpret(s['alpha'])})")
        print(f"            mean abs deviation {s['mean_abs_deviation']:.3f}, "
              f"max {s['max_abs_deviation']:.3f}")
        print(f"            identical across all runs on "
              f"{100 * s['exact_agreement']:.1f}% of memories")

    print(f"\nwrote {OUT}")

if __name__ == "__main__":
    run()