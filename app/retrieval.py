import asyncio
from collections import Counter
from time import perf_counter

from app.config import Settings
from app.domain import SearchHit
from app.model_services import ModelServices


class Retriever:
    def __init__(self, settings: Settings, store, models: ModelServices):
        self.settings = settings
        self.store = store
        self.models = models

    async def search(self, query: str, strategy: str = "hybrid", rerank: bool = True, top_k: int = 5):
        candidates = await self.candidates(query, strategy, top_k)
        return await self.finish(query.strip(), candidates, rerank, top_k)

    async def candidates(self, query: str, strategy: str, top_k: int, timings: dict | None = None):
        query = query.strip()
        if not query:
            raise ValueError("请输入检索问题")
        count = max(self.settings.candidate_count, top_k)
        async def keyword_search():
            started = perf_counter()
            try:
                return await self.store.keyword_search(query, count)
            finally:
                if timings is not None:
                    timings["keyword_ms"] = round((perf_counter() - started) * 1000, 2)

        keyword_task = None
        if strategy in {"keyword", "hybrid"}:
            keyword_task = asyncio.create_task(keyword_search())
        vector_hits = []
        if strategy in {"vector", "hybrid"}:
            started = perf_counter()
            try:
                vector = await self.models.embed_query(query)
                vector_hits = await self.store.vector_search(vector, count)
                threshold = self.settings.vector_score_threshold
                if threshold:
                    vector_hits = [hit for hit in vector_hits if hit.score >= threshold]
            except BaseException:
                if keyword_task:
                    keyword_task.cancel()
                    await asyncio.gather(keyword_task, return_exceptions=True)
                raise
            finally:
                if timings is not None:
                    timings["vector_ms"] = round((perf_counter() - started) * 1000, 2)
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

        return hits

    async def finish(self, query: str, hits: list[SearchHit], rerank: bool, top_k: int):
        if rerank and hits:
            hits = await self.models.rerank(query, hits, len(hits))
            threshold = self.settings.rerank_score_threshold
            if threshold:
                hits = [hit for hit in hits if hit.rerank_score >= threshold]
        cap = self.settings.max_chunks_per_document
        if not cap:
            return hits[:top_k]
        selected = []
        counts = Counter()
        for hit in hits:
            document_id = hit.chunk.document_id
            if counts[document_id] >= cap:
                continue
            selected.append(hit)
            counts[document_id] += 1
            if len(selected) == top_k:
                break
        return selected

