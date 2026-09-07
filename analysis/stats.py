import json
import os
import random
from collections import defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

K = 3
N_BOOTSTRAP = 10000
SEED = 0

# outcome extraction
def hit(record, k=K):
    # Binary outcome - did the gold appear at rank <= k
    gr = record["gold_rank"]
    return gr is not None and gr <= k


def outcomes(records, condition, k=K):
    # probe_id -> bool for one condition
    return {r["probe_id"]: hit(r, k)
            for r in records if r["condition"] == condition}

# mcnemar
def _log_binom_coeff(n, k):
    # log C(n, k) via lgamma to avoid overflow on large n
    import math
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))


def mcnemar(a_outcomes, b_outcomes):
    import math

    shared = set(a_outcomes) & set(b_outcomes)
    b = sum(1 for p in shared if a_outcomes[p] and not b_outcomes[p])
    c = sum(1 for p in shared if not a_outcomes[p] and b_outcomes[p])
    n = b + c

    if n == 0:
        return {"n_pairs": len(shared), "b": 0, "c": 0,
                "p_value": 1.0, "note": "no discordant pairs"}

    lo = min(b, c)
    tail = sum(math.exp(_log_binom_coeff(n, i) - n * math.log(2))
               for i in range(lo + 1))
    p = min(1.0, 2 * tail)

    return {"n_pairs": len(shared), "b": b, "c": c, "p_value": p}

def bootstrap_diff(a_outcomes, b_outcomes, n=N_BOOTSTRAP, seed=SEED,
                   alpha=0.05):
    shared = sorted(set(a_outcomes) & set(b_outcomes))
    if not shared:
        return None

    rng = random.Random(seed)
    m = len(shared)
    point = (sum(a_outcomes[p] for p in shared)
             - sum(b_outcomes[p] for p in shared)) / m

    diffs = []
    for _ in range(n):
        sample = [shared[rng.randrange(m)] for _ in range(m)]
        d = (sum(a_outcomes[p] for p in sample)
             - sum(b_outcomes[p] for p in sample)) / m
        diffs.append(d)
    diffs.sort()

    lo = diffs[int((alpha / 2) * n)]
    hi = diffs[int((1 - alpha / 2) * n) - 1]
    return {"n_probes": m, "diff": point, "ci_low": lo, "ci_high": hi}

def compare(records, cond_a, cond_b, k=K, label=None):
    a = outcomes(records, cond_a, k)
    b = outcomes(records, cond_b, k)
    return {
        "label": label or f"{cond_a} vs {cond_b}",
        "condition_a": cond_a,
        "condition_b": cond_b,
        "recall_a": sum(a.values()) / len(a) if a else None,
        "recall_b": sum(b.values()) / len(b) if b else None,
        "mcnemar": mcnemar(a, b),
        "bootstrap": bootstrap_diff(a, b),
    }

def load(name):
    path = os.path.join(_ROOT, "results", "raw", name)
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def by_category(records, cat):
    return [r for r in records if r["probe_id"][:3] == cat]

# report
def fmt(c):
    bs, mc = c["bootstrap"], c["mcnemar"]
    if bs is None:
        return f"{c['label']:38} no shared probes"
    star = "*" if mc["p_value"] < 0.05 else " "
    spans_zero = bs["ci_low"] <= 0 <= bs["ci_high"]
    return (f"{c['label']:38} "
            f"{100*c['recall_a']:5.1f}% vs {100*c['recall_b']:5.1f}%  "
            f"diff {100*bs['diff']:+6.1f}  "
            f"95% CI [{100*bs['ci_low']:+6.1f}, {100*bs['ci_high']:+6.1f}]"
            f"{'' if not spans_zero else ' (spans 0)'}  "
            f"McNemar b={mc['b']:>2} c={mc['c']:>2} p={mc['p_value']:.3f}{star}")

def run():
    print("=" * 118)
    print(f"LEVEL 1 — paired comparisons, recall@{K}")
    print("=" * 118)
    l1 = load("level1.jsonl")

    print(fmt(compare(l1, "E_activation", "C_dense", label="E vs C, all probes")))
    print(fmt(compare(l1, "C_dense", "D_typed", label="C vs D, all probes")))
    print(fmt(compare(l1, "E_activation", "D_typed", label="E vs D, all probes")))
    print()

    for cat in ("LEX", "PAR", "PC_", "REC", "REP", "SAL"):
        sub = by_category(l1, cat)
        print(fmt(compare(sub, "E_activation", "C_dense",
                          label=f"E vs C, {cat}")))

    print()
    print("=" * 118)
    print("ABLATIONS — each knockout against the full model")
    print("=" * 118)
    ab = load("ablations.jsonl")
    for name in ("E_no_decay", "E_no_salience", "E_no_reinforcement",
                 "E_no_person_conditioning", "E_no_spreading"):
        print(fmt(compare(ab, "E_full", name, label=f"full vs {name}")))

    print()
    print("=" * 118)
    print("SCALING — E vs C at each store size")
    print("=" * 118)
    sc = load("scaling.jsonl")
    sizes = sorted({r["store_size"] for r in sc})
    for size in sizes:
        sub = [r for r in sc if r["store_size"] == size]
        print(fmt(compare(sub, "E_activation", "C_dense",
                          label=f"E vs C, n={size}")))

    print()
    print("* p < 0.05, exact McNemar on discordant pairs.")
    print("b = probes where the first condition hit and the second missed.")
    print("c = the reverse. Only discordant pairs carry information.")
    print()
    print("Category comparisons rest on 5 to 12 probes. Intervals at that size")
    print("are wide by construction and most will span zero. This reflects the")
    print("benchmark's size, not an absence of effect, and is reported rather")
    print("than worked around.")

def scaling_gap_test(records, cond_a="E_activation", cond_b="C_dense",
                     k=K, n=N_BOOTSTRAP, seed=SEED, alpha=0.05):
    sizes = sorted({r["store_size"] for r in records})
    small, large = sizes[0], sizes[-1]

    def outc(size, cond):
        return {r["probe_id"]: hit(r, k) for r in records
                if r["store_size"] == size and r["condition"] == cond}

    a_s, b_s = outc(small, cond_a), outc(small, cond_b)
    a_l, b_l = outc(large, cond_a), outc(large, cond_b)
    shared = sorted(set(a_s) & set(b_s) & set(a_l) & set(b_l))
    if not shared:
        return None

    def gap(a, b, pids):
        return (sum(a[p] for p in pids) - sum(b[p] for p in pids)) / len(pids)

    observed = gap(a_l, b_l, shared) - gap(a_s, b_s, shared)

    rng = random.Random(seed)
    diffs = []
    m = len(shared)
    for _ in range(n):
        draw = [shared[rng.randrange(m)] for _ in range(m)]
        diffs.append(gap(a_l, b_l, draw) - gap(a_s, b_s, draw))
    diffs.sort()

    lo = diffs[int((alpha / 2) * n)]
    hi = diffs[int((1 - alpha / 2) * n) - 1]

    return {
        "small_store": small, "large_store": large,
        "gap_small": gap(a_s, b_s, shared),
        "gap_large": gap(a_l, b_l, shared),
        "change_in_gap": observed,
        "ci_low": lo, "ci_high": hi,
        "n_probes": m,
        "spans_zero": lo <= 0 <= hi,
    }

def holm_bonferroni(labelled_pvalues, alpha=0.05):
    indexed = sorted(enumerate(labelled_pvalues), key=lambda t: t[1][1])
    m = len(indexed)
    out = [None] * m
    running = 0.0
    for rank, (orig_i, (label, p)) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[orig_i] = (label, p, running, running < alpha)
    return out

    try:
        scaling = load("scaling.jsonl")
    except FileNotFoundError:
        scaling = None

    if scaling:
        print()
        print("=" * 78)
        print("SCALING — does the C-E gap widen with store size? (S4)")
        print("=" * 78)
        s = scaling_gap_test(scaling)
        print(f"gap at n={s['small_store']}: {100*s['gap_small']:+.1f} pts")
        print(f"gap at n={s['large_store']}: {100*s['gap_large']:+.1f} pts")
        print(f"change: {100*s['change_in_gap']:+.1f} pts  "
              f"95% CI [{100*s['ci_low']:+.1f}, {100*s['ci_high']:+.1f}]  "
              f"n={s['n_probes']}")
        if s["spans_zero"]:
            print("CI spans zero — the widening is not distinguishable from "
                  "noise at this sample size.")

    cat_ps = []
    for cat in ("LEX", "PAR", "PC_", "REC", "REP", "SAL"):
        sub = by_category(recs, cat)
        m = mcnemar(outcomes(sub, "E_activation"), outcomes(sub, "C_dense"))
        cat_ps.append((cat, m["p_value"]))

    print()
    print("=" * 78)
    print("E vs C BY CATEGORY — Holm-Bonferroni corrected")
    print("=" * 78)
    print(f"{'category':10} {'p':>9} {'adjusted':>10}  significant")
    for label, p, adj, reject in holm_bonferroni(cat_ps):
        print(f"{label:10} {p:>9.4f} {adj:>10.4f}  {reject}")

if __name__ == "__main__":
    run()