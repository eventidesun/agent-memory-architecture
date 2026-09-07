import json
from pathlib import Path

SOURCE = Path("benchmark/locomo/corpus_locomo_conv44.json")
OUTPUT = Path("benchmark/locomo/conv44_review.md")


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))

    memories = sorted(
        data["memories"],
        key=lambda memory: (
            memory["session_id"],
            memory["dialogue_id"],
        ),
    )

    lines = [
        "# LoCoMo conv-44 Review Transcript",
        "",
        f"**Speakers:** {', '.join(data['speakers'])}",
        f"**Sessions:** {data['session_count']}",
        f"**Memories:** {data['memory_count']}",
        "",
        "Use this file only to construct person-conditioning and lexical probes.",
        "",
    ]

    current_session = None

    for memory in memories:
        session_id = memory["session_id"]

        if session_id != current_session:
            current_session = session_id
            lines.extend(
                [
                    "",
                    "---",
                    "",
                    f"## Session {session_id}",
                    "",
                ]
            )

        lines.extend(
            [
                f"### `{memory['memory_id']}`",
                "",
                f"**Speaker:** {memory['speaker']}",
                "",
                f"**Dialogue ID:** `{memory['dialogue_id']}`",
                "",
                memory["text"],
                "",
            ]
        )

    OUTPUT.write_text(
        "\n".join(lines).strip() + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()