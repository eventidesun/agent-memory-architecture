# Screen frozen LoCoMo person-conditioning candidates.
# Pass rule: wrong-speaker lure rank under Condition C <= 5

'''
script:
- queries the complete 675-memory conv-44 Chroma collection
- uses all-MiniLM-L6-v2 and L2 distance
- records the full ranking for every candidate
- checks gold/lure speaker ownership
- writes raw JSONL before printing the summary
- does not modify probe_candidates.json
'''

from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)

CANDIDATES = Path("benchmark/locomo/probe_candidates.json")
CORPUS = Path("benchmark/locomo/corpus_locomo_conv44.json")
CHROMA_DIR = Path("benchmark/locomo/chroma_db")
COLLECTION_NAME = "locomo_conv44_c"

OUTPUT = Path("results/raw/locomo_pc_screening.jsonl")
TEMP_OUTPUT = Path("results/raw/locomo_pc_screening.jsonl.tmp")

EMBEDDER = "all-MiniLM-L6-v2"
PASS_RULE = "lure_rank_c <= 5"
EXPECTED_CANDIDATE_COUNT = 16
EXPECTED_MEMORY_COUNT = 675

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()

def git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True,
            )
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unavailable"

def load_candidates() -> list[dict[str, Any]]:
    if not CANDIDATES.exists():
        raise FileNotFoundError(
            f"Candidate file not found: {CANDIDATES}"
        )

    data = json.loads(
        CANDIDATES.read_text(encoding="utf-8")
    )

    candidates = data.get("person_conditioning")

    if not isinstance(candidates, list):
        raise TypeError(
            "Expected a 'person_conditioning' list."
        )

    if len(candidates) != EXPECTED_CANDIDATE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATE_COUNT} PC candidates, "
            f"found {len(candidates)}."
        )

    candidate_ids = [
        candidate["candidate_id"]
        for candidate in candidates
    ]

    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Duplicate candidate IDs found.")

    return candidates

def validate_candidate_structure(
    candidate: dict[str, Any],
    speaker_names: set[str],
) -> None:
    required = {
        "candidate_id",
        "pair_id",
        "query_speaker",
        "query",
        "gold_memory_id",
        "lure_memory_id",
    }

    missing = required - set(candidate)

    if missing:
        raise ValueError(
            f"{candidate.get('candidate_id', 'unknown')}: "
            f"missing fields {sorted(missing)}"
        )

    if candidate["gold_memory_id"] == candidate["lure_memory_id"]:
        raise ValueError(
            f"{candidate['candidate_id']}: "
            "gold and lure IDs are identical."
        )

    query_lower = candidate["query"].lower()

    for speaker in speaker_names:
        if speaker.lower() in query_lower:
            raise ValueError(
                f"{candidate['candidate_id']}: "
                f"query explicitly contains speaker name {speaker!r}."
            )

def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Do not overwrite a completed "
            "screening run. Preserve it as the frozen raw record."
        )

    if TEMP_OUTPUT.exists():
        TEMP_OUTPUT.unlink()

    if not CORPUS.exists():
        raise FileNotFoundError(f"Corpus not found: {CORPUS}")

    candidates = load_candidates()

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDER
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )

    metric = (collection.metadata or {}).get(
        "hnsw:space",
        "l2",
    )

    if metric != "l2":
        raise ValueError(
            f"Collection metric is {metric!r}; expected 'l2'."
        )

    memory_count = collection.count()

    if memory_count != EXPECTED_MEMORY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MEMORY_COUNT} memories, "
            f"found {memory_count}."
        )

    store = collection.get(
        include=["metadatas"]
    )

    store_ids = store["ids"]
    store_metadatas = store["metadatas"]

    metadata_by_id = dict(
        zip(store_ids, store_metadatas)
    )

    by_speaker: dict[str, int] = {}

    for metadata in store_metadatas:
        speaker = metadata["speaker"]
        by_speaker[speaker] = (
            by_speaker.get(speaker, 0) + 1
        )

    speaker_names = set(by_speaker)

    candidate_hash = sha256_file(CANDIDATES)
    corpus_hash = sha256_file(CORPUS)
    current_git_sha = git_sha()

    screened_at = datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

    rows: list[dict[str, Any]] = []

    for candidate in candidates:
        validate_candidate_structure(
            candidate,
            speaker_names,
        )

        gold_id = candidate["gold_memory_id"]
        lure_id = candidate["lure_memory_id"]

        if gold_id not in metadata_by_id:
            raise ValueError(
                f"{candidate['candidate_id']}: "
                f"gold ID {gold_id!r} is not in the store."
            )

        if lure_id not in metadata_by_id:
            raise ValueError(
                f"{candidate['candidate_id']}: "
                f"lure ID {lure_id!r} is not in the store."
            )

        gold_owner = metadata_by_id[gold_id]["speaker"]
        lure_owner = metadata_by_id[lure_id]["speaker"]

        if gold_owner != candidate["query_speaker"]:
            raise ValueError(
                f"{candidate['candidate_id']}: gold belongs to "
                f"{gold_owner!r}, but query speaker is "
                f"{candidate['query_speaker']!r}."
            )

        if lure_owner == candidate["query_speaker"]:
            raise ValueError(
                f"{candidate['candidate_id']}: lure belongs to "
                "the query speaker; it is not a wrong-speaker lure."
            )

        result = collection.query(
            query_texts=[candidate["query"]],
            n_results=memory_count,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        ranked_ids = result["ids"][0]
        ranked_documents = result["documents"][0]
        ranked_metadatas = result["metadatas"][0]
        ranked_distances = result["distances"][0]

        if len(ranked_ids) != memory_count:
            raise RuntimeError(
                f"{candidate['candidate_id']}: expected a full "
                f"{memory_count}-memory ranking, received "
                f"{len(ranked_ids)} results."
            )

        position_by_id = {
            memory_id: index
            for index, memory_id in enumerate(ranked_ids)
        }

        if gold_id not in position_by_id:
            raise ValueError(
                f"{candidate['candidate_id']}: "
                "gold missing from ranking."
            )

        if lure_id not in position_by_id:
            raise ValueError(
                f"{candidate['candidate_id']}: "
                "lure missing from ranking."
            )

        gold_index = position_by_id[gold_id]
        lure_index = position_by_id[lure_id]

        gold_rank = gold_index + 1
        lure_rank = lure_index + 1

        gold_distance = float(
            ranked_distances[gold_index]
        )
        lure_distance = float(
            ranked_distances[lure_index]
        )

        # under L2 as the lower distance is better
        # positive means the gold is closer than the lure
        distance_margin = (
            lure_distance - gold_distance
        )

        full_ranking = []

        for index, (
            memory_id,
            distance,
            metadata,
        ) in enumerate(
            zip(
                ranked_ids,
                ranked_distances,
                ranked_metadatas,
            ),
            start=1,
        ):
            full_ranking.append(
                {
                    "rank": index,
                    "memory_id": memory_id,
                    "distance": float(distance),
                    "speaker": metadata["speaker"],
                    "session_id": metadata["session_id"],
                    "dialogue_id": metadata["dialogue_id"],
                }
            )

        record = {
            "candidate_id": candidate["candidate_id"],
            "pair_id": candidate["pair_id"],
            "query_speaker": candidate["query_speaker"],
            "query": candidate["query"],
            "gold_memory_id": gold_id,
            "lure_memory_id": lure_id,
            "gold_owner": gold_owner,
            "lure_owner": lure_owner,
            "gold_rank_c": gold_rank,
            "gold_distance_c": gold_distance,
            "lure_rank_c": lure_rank,
            "lure_distance_c": lure_distance,
            "distance_margin_lure_minus_gold": distance_margin,
            "distance_margin_interpretation": (
                "Positive means gold is closer; "
                "negative means lure is closer."
            ),
            "top5_ids": ranked_ids[:5],
            "passes": lure_rank <= 5,
            "pass_rule": PASS_RULE,
            "gold_text": ranked_documents[gold_index],
            "lure_text": ranked_documents[lure_index],
            "full_ranking": full_ranking,
            "k": memory_count,
            "collection": COLLECTION_NAME,
            "metric": metric,
            "embedder": EMBEDDER,
            "condition_c_uses_query_speaker": False,
            "store_composition_by_speaker": by_speaker,
            "candidate_file_sha256": candidate_hash,
            "corpus_file_sha256": corpus_hash,
            "git_sha": current_git_sha,
            "screened_at_utc": screened_at,
        }

        rows.append(record)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TEMP_OUTPUT.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        for row in rows:
            output_file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    os.replace(TEMP_OUTPUT, OUTPUT)

    print(
        f"Store: {memory_count} memories | "
        f"metric={metric} | "
        f"by speaker={by_speaker}"
    )
    print(f"Raw output written to: {OUTPUT}")
    print()

    print(
        f"{'candidate':<22}"
        f"{'asker':<9}"
        f"{'gold':>8}"
        f"{'lure':>8}"
        f"{'margin':>12}"
        f"{'pass':>8}"
    )

    for row in rows:
        print(
            f"{row['candidate_id']:<22}"
            f"{row['query_speaker']:<9}"
            f"{row['gold_rank_c']:>8}"
            f"{row['lure_rank_c']:>8}"
            f"{row['distance_margin_lure_minus_gold']:>12.4f}"
            f"{str(row['passes']):>8}"
        )

    passed = sum(
        row["passes"]
        for row in rows
    )

    print()
    print(
        f"{passed}/{len(rows)} pass "
        f"({PASS_RULE})"
    )

if __name__ == "__main__":
    main()