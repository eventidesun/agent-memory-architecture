# Full-history availability baseline (Condition B)
# k is intentionally ignored: this condition returns the whole store

from retrievers.base import Context, ScoredMemory
from memory import get_or_create_collection

class FullHistoryRetriever:
    name = "B_full_history"

    def retrieve(self, query: str, ctx: Context, k: int) -> list[ScoredMemory]:
        collection = get_or_create_collection(ctx.corpus)
        if collection.count() == 0:
            return []

        results = collection.get() # no query; return the full collection

        return [
            ScoredMemory(memory_id=mem_id, score=0.0, rank=i, text=text)
            for i, (mem_id, text) in enumerate(
                zip(results["ids"], results["documents"]), start=1
            )
        ]