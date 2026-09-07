from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)

CHROMA_PATH = Path(
    "benchmark/locomo/chroma_db"
)

COLLECTION_NAME = "locomo_conv44_c"
MODEL_NAME = "all-MiniLM-L6-v2"


embedding_function = SentenceTransformerEmbeddingFunction(
    model_name=MODEL_NAME
)

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function,
)

count = collection.count()

assert count == 675, (
    f"Expected 675 memories, found {count}"
)

sample = collection.peek(limit=1)

print("PASS: LoCoMo collection opened successfully")
print(f"Collection: {COLLECTION_NAME}")
print(f"Memory count: {count}")
print(f"Example ID: {sample['ids'][0]}")
print(f"Example text: {sample['documents'][0][:200]}")
print(f"Example metadata: {sample['metadatas'][0]}")