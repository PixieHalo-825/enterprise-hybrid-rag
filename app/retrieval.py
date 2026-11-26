import asyncio

from app.config import Settings
from app.domain import SearchHit
from app.model_services import ModelServices


class Retriever:
    def __init__(self, settings: Settings, store, models: ModelServices):
        self.settings = settings
        self.store = store
        self.models = models

    async def search(self, query: str, strategy: str = "hybrid", rerank: bool = True, top_k: int = 5):
        query = query.strip()
        if not query:
            raise ValueError("请输入检索问题")
        count = max(self.settings.candidate_count, top_k)
        keyword_task = None
        if strategy in {"keyword", "hybrid"}:
            keyword_task = asyncio.create_task(self.store.keyword_search(query, count))
        vector_hits = []
        if strategy in {"vector", "hybrid"}:
            try:
                vector = await self.models.embed_query(query)
                vector_hits = await self.store.vector_search(vector, count)
            except BaseException:
                if keyword_task:
                    keyword_task.cancel()
                    await asyncio.gather(keyword_task, return_exceptions=True)
                raise
        keyword_hits = await keyword_task if keyword_task else []

        if strategy == "hybrid":
            merged: dict[str, SearchHit] = {}
            constant = self.settings.rrf_constant
            for rank, hit in enumerate(keyword_hits, start=1):
                merged[hit.chunk.id] = SearchHit(
                    chunk=hit.chunk, score=self.settings.keyword_weight / (constant + rank), keyword_rank=rank,
                )
            for rank, hit in enumerate(vector_hits, start=1):
                weighted_score = (1 - self.settings.keyword_weight) / (constant + rank)
                if hit.chunk.id not in merged:
                    merged[hit.chunk.id] = SearchHit(chunk=hit.chunk, score=0)
                merged[hit.chunk.id].score += weighted_score
                merged[hit.chunk.id].vector_rank = rank
            hits = sorted(merged.values(), key=lambda hit: (-hit.score, hit.chunk.id))[:count]
        elif strategy == "keyword":
            hits = keyword_hits
            for rank, hit in enumerate(hits, start=1):
                hit.keyword_rank = rank
        elif strategy == "vector":
            hits = vector_hits
            for rank, hit in enumerate(hits, start=1):
                hit.vector_rank = rank
        else:
            raise ValueError("不支持的检索策略")

        if rerank:
            return await self.models.rerank(query, hits, top_k)
        return hits[:top_k]

