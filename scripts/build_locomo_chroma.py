# Build the separate persistent Chroma store for LoCoMo conv-44

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)

CORPUS_PATH = Path(
    "benchmark/locomo/corpus_locomo_conv44.json"
)

CHROMA_PATH = Path(
    "benchmark/locomo/chroma_db"
)

COLLECTION_NAME = "locomo_conv44_c"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 200


def main() -> None:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Processed corpus not found: {CORPUS_PATH}"
        )

    corpus = json.loads(
        CORPUS_PATH.read_text(encoding="utf-8")
    )

    memories = corpus.get("memories")

    if not isinstance(memories, list):
        raise TypeError(
            "Expected corpus_locomo_conv44.json to contain "
            "a top-level 'memories' list."
        )

    if not memories:
        raise ValueError("The LoCoMo memory list is empty.")

    ids = [memory["memory_id"] for memory in memories]
    documents = [memory["text"] for memory in memories]

    metadatas = [
        {
            "conversation_id": memory["conversation_id"],
            "speaker": memory["speaker"],
            "session_id": int(memory["session_id"]),
            "dialogue_id": memory["dialogue_id"],
        }
        for memory in memories
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate memory IDs were found.")

    if any(not document.strip() for document in documents):
        raise ValueError("At least one memory has empty text.")

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # Rebuild deterministically instead of adding duplicates.
    try:
        client.delete_collection(
            name=COLLECTION_NAME
        )
        print(
            f"Deleted existing collection: "
            f"{COLLECTION_NAME}"
        )
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "l2"},
    )

    for start in range(0, len(memories), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(memories))

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

        print(
            f"Added memories {start + 1}–{end}"
        )

    final_count = collection.count()

    if final_count != len(memories):
        raise RuntimeError(
            f"Expected {len(memories)} memories, "
            f"but Chroma contains {final_count}."
        )

    print()
    print("LoCoMo Chroma store created successfully.")
    print(f"Database path: {CHROMA_PATH}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Embedding model: {MODEL_NAME}")
    print("Distance metric: L2")
    print(f"Memory count: {final_count}")

if __name__ == "__main__":
    main()