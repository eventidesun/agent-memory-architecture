# Dense semantic retrieval baseline (Condition C)

from retrievers.base import Context, ScoredMemory
from memory import retrieve_scored


class DenseRetriever:
    name = "C_dense"

    def retrieve(self, query: str, ctx: Context, k: int) -> list[ScoredMemory]:
        raw = retrieve_scored(ctx.corpus, query, n_results=k)

        return [
            ScoredMemory(
                memory_id = m.memory_id,
                score = m.distance, # lower is better for dense retrieval
                rank = m.rank,
                text = m.text,
            )
            for m in raw
        ]