import json
import os
import random
import statistics

from activation.spreading import cosine
from memory import get_or_create_collection

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = 400


def pairwise_stats(embeddings, n_pairs=SAMPLE, seed=0):
    rng = random.Random(seed)
    n = len(embeddings)
    sims = []
    for _ in range(n_pairs):
        i, j = rng.sample(range(n), 2)
        sims.append(cosine(embeddings[i], embeddings[j]))
    return {
        "n_memories": n,
        "mean": statistics.mean(sims),
        "sd": statistics.stdev(sims),
        "min": min(sims),
        "max": max(sims),
    }

def run(real="primary", synthetic="synthetic"):
    out = {}
    for label, corpus in (("real", real), ("synthetic", synthetic)):
        col = get_or_create_collection(corpus)
        stored = col.get(include=["embeddings"])
        embs = [list(e) for e in stored["embeddings"]]
        out[label] = pairwise_stats(embs)

    print(f"{'set':12} {'n':>5} {'mean cos':>10} {'sd':>8} {'min':>8} {'max':>8}")
    for label, s in out.items():
        print(f"{label:12} {s['n_memories']:>5} {s['mean']:>10.4f} "
              f"{s['sd']:>8.4f} {s['min']:>8.4f} {s['max']:>8.4f}")

    r, s = out["real"], out["synthetic"]
    print()
    if s["mean"] > r["mean"] + 0.02:
        print(f"Synthetic set is more homogeneous "
              f"(mean cosine {s['mean']:.3f} vs {r['mean']:.3f}).")
        print("Injected memories cluster more tightly than real ones, so they")
        print("compete less. Report the scaling curve as a lower bound on")
        print("degradation.")
    elif s["mean"] < r["mean"] - 0.02:
        print("Synthetic set is more dispersed than the real corpus.")
        print("Unexpected — check the generated text before proceeding.")
    else:
        print("Spread is comparable. The homogeneity caveat is not needed.")

if __name__ == "__main__":
    run()