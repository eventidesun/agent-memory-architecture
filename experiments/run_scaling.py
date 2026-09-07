import json
import os
import time
from collections import defaultdict

from retrievers.base import Context
from retrievers.stateless import StatelessRetriever
from retrievers.full_history import FullHistoryRetriever
from retrievers.dense import DenseRetriever
from retrievers.typed import TypedRetriever
from retrievers.activation import ActivationRetriever
from experiments.records import build_record, append_record, git_sha
from memory import client, get_or_create_collection, store_memory

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBES = os.path.join(_ROOT, "benchmark", "probes.json")
PRIMARY = os.path.join(_ROOT, "benchmark", "corpus_primary.json")
SYNTHETIC = os.path.join(_ROOT, "benchmark", "corpus_synthetic.json")
OUT = os.path.join(_ROOT, "results", "raw", "scaling.jsonl")

STORE_SIZES = [49, 100, 200, 350, 515]

SEED = 0
K = max(STORE_SIZES)
CURRENT_TIME = 6.0
SESSION_ID = 6

# Rough token estimate, not exact tokenization
CHARS_PER_TOKEN = 4.0
USD_PER_1K_INPUT_TOKENS = 0.0025 # gpt-4o input pricing at time of writing (August 2026)

def label_lookup():
    out = {}
    for corpus in ("primary", "synthetic"):
        col = get_or_create_collection(corpus)
        got = col.get(include=["metadatas"])
        for mid, m in zip(got["ids"], got["metadatas"]):
            out[(corpus, mid)] = m
    return out

def build_store(size, primary, synthetic, labels):
    name = f"scale_{size}"
    try:
        client.delete_collection(name=f"corpus_{name}")
    except Exception:
        pass

    def add(source_corpus, pid, i, e):
        mid = f"{pid}_{i}"
        store_memory(corpus_name=name, user_message=e["user_message"],
                     agent_response=e["agent_response"],
                     session_id=e["session_id"], speaker=pid, memory_id=mid)
        col = get_or_create_collection(name)
        meta = dict(col.get(ids=[mid], include=["metadatas"])["metadatas"][0])
        src = labels.get((source_corpus, mid), {})
        meta["type"] = src.get("type", "fact")
        meta["salience"] = src.get("salience", 0.0)
        meta["importance"] = src.get("importance", 0.0)
        meta["labelled"] = True
        log = e.get("presentation_log", [float(e["session_id"])])
        meta["presentation_log"] = json.dumps(log)
        col.update(ids=[mid], metadatas=[meta])

    by_speaker = defaultdict(list)
    for e in primary:
        by_speaker[e["speaker"]].append(e)

    stored = 0
    for pid, exchanges in by_speaker.items():
        for i, e in enumerate(exchanges):
            add("primary", pid, i, e)
            stored += 1

    syn_by_speaker = defaultdict(list)
    for e in synthetic:
        syn_by_speaker[e["speaker"]].append(e)

    for pid in sorted(syn_by_speaker):
        for i, e in enumerate(syn_by_speaker[pid]):
            if stored >= size:
                break
            add("synthetic", pid, i, e)
            stored += 1
        if stored >= size:
            break

    col = get_or_create_collection(name)
    speakers = {m["speaker"] for m in
                col.get(include=["metadatas"])["metadatas"]}
    return name, col.count(), len(speakers)


def operational(ranked):
    """Prompt cost of what this condition selected."""
    chars = sum(len(m.text) for m in ranked)
    tokens = int(chars / CHARS_PER_TOKEN)
    return {
        "prompt_chars": chars,
        "prompt_tokens": tokens,
        "estimated_cost_usd": round(tokens / 1000 * USD_PER_1K_INPUT_TOKENS, 6),
    }

def run():
    with open(PROBES) as f:
        probes = json.load(f)
    with open(PRIMARY) as f:
        primary = json.load(f)
    with open(SYNTHETIC) as f:
        synthetic = json.load(f)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        os.remove(OUT)

    sha = git_sha()

    labels = label_lookup()

    for size in STORE_SIZES:
        name, actual, n_speakers = build_store(size, primary, synthetic, labels)
        print(f"\nstore {size:>4}  built {actual} memories, {n_speakers} speakers")

        retrievers = [
            StatelessRetriever(),
            FullHistoryRetriever(),
            DenseRetriever(),
            TypedRetriever(),
            ActivationRetriever(seed=SEED, reinforce=False),
        ]

        for r in retrievers:
            for probe in probes:
                ctx = Context(
                    speaker=probe["speaker"],
                    current_time=probe.get("current_time", CURRENT_TIME),
                    session_id=probe.get("session_id", SESSION_ID),
                    corpus=name,
                )
                t0 = time.perf_counter()
                ranked = r.retrieve(probe["query"], ctx, K)
                latency_ms = (time.perf_counter() - t0) * 1000

                extras = {
                    "store_size": actual,
                    "n_speakers": n_speakers,
                    "retrieval_latency_ms": round(latency_ms, 3),
                    "generation_latency_ms": None,
                    "git_sha": sha,
                    **operational(ranked),
                }
                if r.name == "D_typed":
                    extras["inferred_type"] = r.last_inferred_type

                append_record(build_record(probe, r.name, SEED, ranked, extras),
                              OUT)
            print(f"  {r.name:16} done")

if __name__ == "__main__":
    run()