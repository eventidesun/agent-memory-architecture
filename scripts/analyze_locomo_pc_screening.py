from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

RAW = Path("results/raw/locomo_pc_screening.jsonl")
CORPUS = Path("benchmark/locomo/corpus_locomo_conv44.json")
OUTPUT = Path("results/locomo_pc_screening_analysis.json")

EXPECTED_RECORDS = 16

def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return json.loads(path.read_text(encoding="utf-8"))

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    rows = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on line {line_number}: {error}"
            ) from error

    return rows

def load_speaker_map() -> dict[str, str]:
    data = load_json(CORPUS)

    if isinstance(data, list):
        memories = data
    else:
        memories = data.get("memories")

    if not isinstance(memories, list):
        raise TypeError(
            "Expected the corpus file to contain a 'memories' list."
        )

    speaker_by_id = {}

    for memory in memories:
        memory_id = memory.get("memory_id") or memory.get("id")

        speaker = (
            memory.get("speaker")
            or (memory.get("metadata") or {}).get("speaker")
        )

        if not memory_id or not speaker:
            raise ValueError(
                "Could not find a memory ID or speaker in corpus entry. "
                f"Available keys: {list(memory)[:10]}"
            )

        speaker_by_id[memory_id] = speaker

    return speaker_by_id


def assign_regime(
    record: dict[str, Any],
) -> tuple[str, bool]:
    """
    Return:
    - descriptive regime label
    - whether Condition C ranked the gold below position 50
    """
    if record["passes"]:
        return "passed", False

    gold_rank = record["gold_rank_c"]
    lure_rank = record["lure_rank_c"]

    if gold_rank <= 5:
        return "trivial_for_C", False

    if lure_rank < gold_rank:
        return (
            "inversion_outside_window",
            gold_rank > 50,
        )

    return (
        "diffuse_crowding",
        gold_rank > 50,
    )


def analyse_pairs(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["pair_id"]].append(row)

    pair_results = []

    for pair_id, pair_rows in sorted(grouped.items()):
        if len(pair_rows) != 2:
            continue

        first, second = pair_rows

        identical_query = (
            first["query"] == second["query"]
        )

        swapped_gold_lure = (
            first["gold_memory_id"]
            == second["lure_memory_id"]
            and first["lure_memory_id"]
            == second["gold_memory_id"]
        )

        same_top5 = (
            first["top5_ids"]
            == second["top5_ids"]
        )

        wrong_share_sum = (
            first["wrong_speaker_share"]
            + second["wrong_speaker_share"]
        )

        pair_results.append(
            {
                "pair_id": pair_id,
                "candidate_ids": [
                    first["candidate_id"],
                    second["candidate_id"],
                ],
                "query_speakers": [
                    first["query_speaker"],
                    second["query_speaker"],
                ],
                "identical_query": identical_query,
                "swapped_gold_lure": swapped_gold_lure,
                "same_top5_ranking": same_top5,
                "wrong_speaker_share_sum": wrong_share_sum,
                "is_clean_speaker_swap_pair": (
                    identical_query
                    and swapped_gold_lure
                ),
            }
        )

    return pair_results


def main() -> None:
    speaker_by_id = load_speaker_map()
    records = load_jsonl(RAW)

    if len(records) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} screening records, "
            f"found {len(records)}."
        )

    rows = []

    for record in records:
        top5_ids = record.get("top5_ids")

        if not isinstance(top5_ids, list):
            raise TypeError(
                f"{record['candidate_id']}: top5_ids is missing "
                "or is not a list."
            )

        if len(top5_ids) != 5:
            raise ValueError(
                f"{record['candidate_id']}: expected exactly five "
                f"top-five IDs, found {len(top5_ids)}."
            )

        missing_ids = [
            memory_id
            for memory_id in top5_ids
            if memory_id not in speaker_by_id
        ]

        if missing_ids:
            raise ValueError(
                f"{record['candidate_id']}: top-five IDs are missing "
                f"from the corpus: {missing_ids}"
            )

        top5_speakers = [
            speaker_by_id[memory_id]
            for memory_id in top5_ids
        ]

        wrong_speaker_count = sum(
            speaker != record["query_speaker"]
            for speaker in top5_speakers
        )

        regime, gold_rank_gt_50 = assign_regime(
            record
        )

        rows.append(
            {
                "candidate_id": record["candidate_id"],
                "pair_id": record["pair_id"],
                "query_speaker": record["query_speaker"],
                "query": record["query"],
                "gold_memory_id": record["gold_memory_id"],
                "lure_memory_id": record["lure_memory_id"],
                "gold_rank_c": record["gold_rank_c"],
                "lure_rank_c": record["lure_rank_c"],
                "inversion": (
                    record["lure_rank_c"]
                    < record["gold_rank_c"]
                ),
                "wrong_speaker_top5_count": (
                    wrong_speaker_count
                ),
                "wrong_speaker_share": (
                    wrong_speaker_count
                    / len(top5_speakers)
                ),
                "top5_ids": top5_ids,
                "top5_speakers": top5_speakers,
                "regime": regime,
                "gold_rank_gt_50": gold_rank_gt_50,
            }
        )

    pair_analysis = analyse_pairs(rows)

    regime_counts = Counter(
        row["regime"]
        for row in rows
    )

    mean_wrong_speaker_share = (
        sum(
            row["wrong_speaker_share"]
            for row in rows
        )
        / len(rows)
    )

    summary = {
        "n_candidates": len(rows),
        "passed_under_frozen_rule": sum(
            row["regime"] == "passed"
            for row in rows
        ),
        "regime_counts": dict(regime_counts),
        "mean_wrong_speaker_top5_share": (
            mean_wrong_speaker_share
        ),
        "inversions_total": sum(
            row["inversion"]
            for row in rows
        ),
        "gold_rank_gt_50_total": sum(
            row["gold_rank_gt_50"]
            for row in rows
        ),
        "clean_identical_query_swap_pairs": sum(
            pair["is_clean_speaker_swap_pair"]
            for pair in pair_analysis
        ),
        "notes": [
            (
                "Regime labels are descriptive and were defined "
                "after screening."
            ),
            (
                "Wrong-speaker shares use the logged top five only."
            ),
            (
                "The composition of every memory ranked above the "
                "gold is not available from these records."
            ),
            (
                "gold_rank_gt_50 means deeply ranked by Condition C; "
                "it does not establish that the memory is unreachable "
                "by other retrieval conditions."
            ),
        ],
    }

    output = {
        "per_candidate": rows,
        "pair_analysis": pair_analysis,
        "summary": summary,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"{'candidate':<20}"
        f"{'asker':<9}"
        f"{'gold':>6}"
        f"{'lure':>6}"
        f"{'inv':>6}"
        f"{'wrong':>8}  "
        f"regime"
    )

    for row in rows:
        deep_label = (
            " (gold rank > 50)"
            if row["gold_rank_gt_50"]
            else ""
        )

        print(
            f"{row['candidate_id']:<20}"
            f"{row['query_speaker']:<9}"
            f"{row['gold_rank_c']:>6}"
            f"{row['lure_rank_c']:>6}"
            f"{str(row['inversion']):>6}"
            f"{row['wrong_speaker_share']:>8.2f}  "
            f"{row['regime']}"
            f"{deep_label}"
        )

    print()
    print("Regime counts:", dict(regime_counts))
    print(
        "Mean wrong-speaker top-five share:",
        f"{mean_wrong_speaker_share:.2f}",
    )
    print(
        "Inversions:",
        f"{summary['inversions_total']}/{len(rows)}",
    )

    print("\nIdentical-query speaker-swap pairs:")

    for pair in pair_analysis:
        if not pair["is_clean_speaker_swap_pair"]:
            continue

        print(
            f"{pair['pair_id']}: "
            f"same top five={pair['same_top5_ranking']}, "
            f"wrong-share sum="
            f"{pair['wrong_speaker_share_sum']:.2f}"
        )

if __name__ == "__main__":
    main()