import json
import re
from pathlib import Path

SOURCE = Path("benchmark/locomo/locomo10.json")
OUTPUT = Path("benchmark/locomo/corpus_locomo_conv44.json")
TARGET_CONVERSATION = "conv-44"

def clean_text(value) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())

def get_session_number(key: str) -> int | None:
    match = re.fullmatch(r"session_(\d+)", key)
    if match is None:
        return None
    return int(match.group(1))

def build_memory_text(turn: dict) -> tuple[str, str | None]:
    text = clean_text(turn.get("text"))
    caption = clean_text(turn.get("blip_caption")) or None

    if text and caption:
        return f"{text} [Image: {caption}]", caption

    if caption:
        return f"[Image: {caption}]", caption

    return text, None

def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Could not find source file: {SOURCE}")

    data = json.loads(SOURCE.read_text(encoding="utf-8"))

    if not isinstance(data, list):
        raise TypeError(
            f"Expected the top-level JSON value to be a list, "
            f"but found {type(data).__name__}"
        )

    sample = next(
        (
            item
            for item in data
            if item.get("sample_id") == TARGET_CONVERSATION
        ),
        None,
    )

    if sample is None:
        available_ids = [item.get("sample_id") for item in data]
        raise ValueError(
            f"{TARGET_CONVERSATION} was not found. "
            f"Available IDs: {available_ids}"
        )

    conversation = sample.get("conversation")

    if not isinstance(conversation, dict):
        raise TypeError(
            f"{TARGET_CONVERSATION} does not contain a valid conversation"
        )

    session_keys = []

    for key in conversation:
        number = get_session_number(key)
        if number is not None:
            session_keys.append((number, key))

    session_keys.sort(key=lambda item: item[0])

    memories = []
    excluded_turns = []

    for session_id, session_key in session_keys:
        turns = conversation.get(session_key, [])
        session_date_time = conversation.get(
            f"{session_key}_date_time"
        )

        if not isinstance(turns, list):
            raise TypeError(f"{session_key} is not a list of turns")

        for turn_number, turn in enumerate(turns, start=1):
            if not isinstance(turn, dict):
                excluded_turns.append(
                    {
                        "session_id": session_id,
                        "turn_number": turn_number,
                        "reason": "Turn was not a JSON object",
                    }
                )
                continue

            speaker = clean_text(turn.get("speaker"))
            dialogue_id = clean_text(turn.get("dia_id"))
            stored_text, image_caption = build_memory_text(turn)

            if not stored_text:
                excluded_turns.append(
                    {
                        "session_id": session_id,
                        "turn_number": turn_number,
                        "dialogue_id": dialogue_id or None,
                        "speaker": speaker or None,
                        "reason": "No usable text or image caption",
                    }
                )
                continue

            if not dialogue_id:
                dialogue_id = f"{session_key}_turn_{turn_number}"

            safe_dialogue_id = re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                dialogue_id,
            ).strip("_")

            memory = {
                "memory_id": f"LC44_{safe_dialogue_id}",
                "conversation_id": TARGET_CONVERSATION,
                "speaker": speaker,
                "session_id": session_id,
                "session_date_time": session_date_time,
                "dialogue_id": dialogue_id,
                "text": stored_text,
                "source_text": clean_text(turn.get("text")),
                "source_image_caption": image_caption,
                "presentation_log": [float(session_id)],
            }

            memories.append(memory)

    memory_ids = [memory["memory_id"] for memory in memories]

    if len(memory_ids) != len(set(memory_ids)):
        duplicates = sorted(
            {
                memory_id
                for memory_id in memory_ids
                if memory_ids.count(memory_id) > 1
            }
        )
        raise ValueError(f"Duplicate memory IDs found: {duplicates}")

    speakers = sorted(
        {
            memory["speaker"]
            for memory in memories
            if memory["speaker"]
        }
    )

    output = {
        "corpus_id": "locomo_conv44_external_v1",
        "source_file": str(SOURCE),
        "source_sample_id": TARGET_CONVERSATION,
        "speakers": speakers,
        "time_unit": "session_index",
        "memory_unit": "one_speaker_turn",
        "image_policy": "append_blip_caption",
        "presentation_policy": "original_write_only",
        "session_count": len(session_keys),
        "memory_count": len(memories),
        "excluded_turn_count": len(excluded_turns),
        "memories": memories,
        "excluded_turns": excluded_turns,
    }

    OUTPUT.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote: {OUTPUT}")
    print(f"Speakers: {speakers}")
    print(f"Sessions: {len(session_keys)}")
    print(f"Memories: {len(memories)}")
    print(f"Excluded turns: {len(excluded_turns)}")

if __name__ == "__main__":
    main()