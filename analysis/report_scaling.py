# Print scaling results from the saved experiment records

import json
import os
from collections import defaultdict

from analysis.metrics import recall_at_k

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 3


def load():
    path = os.path.join(_ROOT, "results", "raw", "scaling.jsonl")
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(x):
    return "  --  " if x is None else f"{100*x:5.1f}%"


def run():
    recs = load()

    by_size_cond = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_size_cond[r["store_size"]][r["condition"]].append(r)

    sizes = sorted(by_size_cond)

    print("=" * 90)
    print(f"RECALL@{K} BY STORE SIZE")
    print("=" * 90)
    conds = ["C_dense", "D_typed", "E_activation"]
    print(f"{'size':>6} {'speakers':>9}  " + "".join(f"{c:>14}" for c in conds)
          + f"{'E - C':>10}")
    for size in sizes:
        n_spk = by_size_cond[size][conds[0]][0]["n_speakers"] if by_size_cond[size][conds[0]] else "?"
        row = f"{size:>6} {n_spk:>9}  "
        vals = {}
        for c in conds:
            v = recall_at_k(by_size_cond[size].get(c, []), K)
            vals[c] = v
            row += f"{pct(v):>14}"
        gap = vals["E_activation"] - vals["C_dense"] if vals["E_activation"] and vals["C_dense"] else None
        row += f"{'--' if gap is None else f'{100*gap:+6.1f}':>10}"
        print(row)

    print()
    print("=" * 90)
    print("REPETITION CATEGORY — E vs C, the S6 claim")
    print("=" * 90)
    for size in sizes:
        row = f"{size:>6}  "
        for c in conds:
            sub = [r for r in by_size_cond[size].get(c, []) if r["probe_id"][:3] == "REP"]
            row += f"{c}: {pct(recall_at_k(sub, K)):>10}  "
        print(row)

    print()
    print("=" * 90)
    print("CONDITION B — OPERATIONAL COST")
    print("=" * 90)
    print(f"{'size':>6}  {'tokens':>10}  {'est. cost':>12}  {'latency ms':>12}")
    for size in sizes:
        b = by_size_cond[size].get("B_full_history", [])
        if not b:
            continue
        tok = sum(r["prompt_tokens"] for r in b) / len(b)
        cost = sum(r["estimated_cost_usd"] for r in b) / len(b)
        lat = sum(r["retrieval_latency_ms"] for r in b) / len(b)
        print(f"{size:>6}  {tok:>10.0f}  ${cost:>10.5f}  {lat:>11.2f}")

if __name__ == "__main__":
    run()