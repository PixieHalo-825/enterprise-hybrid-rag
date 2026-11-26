import asyncio
from pathlib import Path

from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk

from app.config import Settings
from app.domain import Chunk, Document, SearchHit
from app.pagination import decode_cursor, encode_cursor


def chinese_analysis():
    return {
        "index": {"max_ngram_diff": 2},
        "analysis": {
            "tokenizer": {
                "finance_ngram": {"type": "ngram", "min_gram": 2, "max_gram": 4, "token_chars": ["letter", "digit"]}
            },
            "analyzer": {"finance_text": {"tokenizer": "finance_ngram", "filter": ["lowercase"]}},
        },
    }


class EnterpriseStore:
    document_index = "knowledge-documents-v1"
    chunk_index = "knowledge-chunks-v1"

    def __init__(self, settings: Settings):
        self.settings = settings
        auth = None
        if settings.elasticsearch_username:
            auth = (settings.elasticsearch_username, settings.elasticsearch_password)
        self.es = AsyncElasticsearch(settings.elasticsearch_url, basic_auth=auth, request_timeout=60, max_retries=0)
        self.originals_dir = settings.data_dir / "enterprise" / "originals"
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()

    async def initialize(self):
        await self.es.info()
        expected = {"embedding_model": self.settings.embedding_model,
                    "embedding_dimensions": self.settings.embedding_dimensions,
                    "embedding_endpoint_hash": self.settings.embedding_endpoint_hash()}
        if not await self.es.indices.exists(index=self.document_index):
            await self.es.indices.create(index=self.document_index, body={"settings": chinese_analysis(), "mappings": {"_meta": expected, "properties": {
                "id": {"type": "keyword"}, "filename": {"type": "text", "analyzer": "finance_text"},
                "created_at": {"type": "date"}, "embedding_model": {"type": "keyword"},
                "embedding_endpoint_hash": {"type": "keyword"},
            }}})
        if not await self.es.indices.exists(index=self.chunk_index):
            await self.es.indices.create(index=self.chunk_index, body={
                "settings": chinese_analysis(),
                "mappings": {"_meta": expected, "properties": {
                    "id": {"type": "keyword"}, "document_id": {"type": "keyword"},
                    "filename": {"type": "text", "analyzer": "finance_text"},
                    "text": {"type": "text", "analyzer": "finance_text"},
                    "page": {"type": "integer"}, "ordinal": {"type": "integer"},
                    "embedding": {"type": "dense_vector", "dims": self.settings.embedding_dimensions,
                                  "index": True, "similarity": "cosine"},
                }},
            })
        for index in (self.document_index, self.chunk_index):
            mapping = await self.es.indices.get_mapping(index=index)
            properties = mapping[index]["mappings"]
            if properties.get("_meta") != expected:
                raise ValueError("Elasticsearch 索引的向量模型、维度或服务地址与当前配置不一致，请重新建立索引")
            if index == self.chunk_index and properties["properties"]["embedding"]["dims"] != self.settings.embedding_dimensions:
                raise ValueError("Elasticsearch 索引向量维度与当前配置不一致，请重新建立索引")

    async def add_document(self, document: Document, chunks: list[Chunk], vectors, original: bytes):
        async with self.lock:
            if await self.es.exists(index=self.document_index, id=document.id):
                raise ValueError("该文档已在知识库中")
            if len(chunks) != len(vectors):
                raise ValueError("文档分块与向量数量不一致")
            original_path = self.originals_dir / document.id
            original_path.write_bytes(original)
            actions = (
                {"_index": self.chunk_index, "_id": chunk.id,
                 "_source": {**chunk.model_dump(), "embedding": vector}}
                for chunk, vector in zip(chunks, vectors, strict=True)
            )
            try:
                await async_bulk(self.es, actions, chunk_size=200, refresh="wait_for")
                await self.es.index(index=self.document_index, id=document.id, document=document.model_dump(), refresh="wait_for")
            except Exception:
                await self.es.delete_by_query(index=self.chunk_index, query={"term": {"document_id": document.id}}, refresh=True)
                original_path.unlink(missing_ok=True)
                raise

    async def delete_document(self, document_id: str):
        async with self.lock:
            if not await self.es.exists(index=self.document_index, id=document_id):
                raise KeyError(document_id)
            await self.es.delete_by_query(index=self.chunk_index, query={"term": {"document_id": document_id}}, refresh=True)
            await self.es.delete(index=self.document_index, id=document_id, refresh="wait_for")
            (self.originals_dir / document_id).unlink(missing_ok=True)

    async def list_documents(self, limit: int = 50, query: str = "", cursor: str | None = None):
        query = query.strip()
        condition = {"match_all": {}}
        if query:
            condition = {"bool": {"should": [{"term": {"id": query}}, {"match": {"filename": query}}], "minimum_should_match": 1}}
        body = {"size": limit + 1, "query": condition, "sort": [{"created_at": "desc"}, {"id": "asc"}]}
        if cursor:
            body["search_after"] = decode_cursor(cursor)
        result = await self.es.search(index=self.document_index, body=body)
        hits = result["hits"]["hits"]
        page = hits[:limit]
        next_cursor = encode_cursor(page[-1]["sort"]) if len(hits) > limit else None
        return [Document.model_validate(item["_source"]) for item in page], next_cursor

    async def get_document(self, document_id: str):
        if not await self.es.exists(index=self.document_index, id=document_id):
            return None
        result = await self.es.get(index=self.document_index, id=document_id)
        return Document.model_validate(result["_source"])

    async def original_path(self, document_id: str):
        if not await self.get_document(document_id):
            raise KeyError(document_id)
        return self.originals_dir / document_id

    async def stats(self):
        documents, chunks = await asyncio.gather(
            self.es.count(index=self.document_index), self.es.count(index=self.chunk_index),
        )
        return {"documents": documents["count"], "chunks": chunks["count"]}

    def _hits(self, result):
        return [SearchHit(chunk=Chunk.model_validate(item["_source"]), score=float(item["_score"]))
                for item in result["hits"]["hits"]]

    async def keyword_search(self, query: str, limit: int):
        result = await self.es.search(index=self.chunk_index, body={
            "size": limit, "_source": {"excludes": ["embedding"]},
            "query": {"multi_match": {"query": query, "fields": ["filename^2", "text"]}},
        })
        return self._hits(result)

    async def vector_search(self, vector: list[float], limit: int):
        result = await self.es.search(index=self.chunk_index, body={
            "size": limit, "_source": {"excludes": ["embedding"]},
            "knn": {"field": "embedding", "query_vector": vector, "k": limit,
                    "num_candidates": min(1000, max(100, limit * 5))},
        })
        return self._hits(result)

    async def close(self):
        await self.es.close()

