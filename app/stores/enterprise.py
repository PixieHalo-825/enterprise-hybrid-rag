import asyncio
import logging

from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk, async_scan

from app.config import Settings
from app.domain import Chunk, Document, SearchHit
from app.pagination import decode_cursor, encode_cursor
from app.stores.local import atomic_bytes, run_in_thread

logger = logging.getLogger("knowledge")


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

    def __init__(self, settings: Settings, generation: str | None = None, require_existing: bool = False):
        self.settings = settings
        self.require_existing = require_existing and bool(generation)
        if generation:
            self.document_index = f"knowledge-documents-{generation}"
            self.chunk_index = f"knowledge-chunks-{generation}"
        auth = None
        if settings.elasticsearch_username:
            auth = (settings.elasticsearch_username, settings.elasticsearch_password)
        self.es = AsyncElasticsearch(settings.elasticsearch_url, basic_auth=auth, request_timeout=60, max_retries=0)
        self.originals_dir = settings.data_dir / "enterprise" / "originals"
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()

    @property
    def keyword_fields(self):
        return (self.settings.es_analyzer, "standard")

    def _text_mapping(self, current=None):
        analyzers = {name: {"type": "text", "analyzer": name} for name in self.keyword_fields}
        current = current or {"type": "text", "analyzer": "standard"}
        return {**current, "fields": {**current.get("fields", {}), **analyzers}}

    def _filename_mapping(self, current=None):
        mapping = self._text_mapping(current)
        mapping["fields"]["exact"] = {"type": "keyword"}
        return mapping

    async def initialize(self):
        await self.es.info()
        identity = {"embedding_model": self.settings.embedding_model,
                    "embedding_dimensions": self.settings.embedding_dimensions,
                    "embedding_endpoint_hash": self.settings.embedding_endpoint_hash()}
        expected = {**identity, "keyword_schema": 2, "keyword_analyzer": self.settings.es_analyzer}
        layouts = {
            self.document_index: {"id": {"type": "keyword"}, "filename": self._filename_mapping(),
                                  "created_at": {"type": "date"}, "embedding_model": {"type": "keyword"},
                                  "embedding_endpoint_hash": {"type": "keyword"}},
            self.chunk_index: {"id": {"type": "keyword"}, "document_id": {"type": "keyword"},
                               "filename": self._text_mapping(), "text": self._text_mapping(),
                               "page": {"type": "integer"}, "page_end": {"type": "integer"},
                               "ordinal": {"type": "integer"}, "embedding": {
                                   "type": "dense_vector", "dims": self.settings.embedding_dimensions,
                                   "index": True, "similarity": "cosine",
                               }},
        }
        exists = {index: await self.es.indices.exists(index=index) for index in layouts}
        if self.require_existing and not all(exists.values()):
            raise ValueError("当前 Elasticsearch 向量索引不完整，请检查索引数据")
        for index, found in exists.items():
            if not found:
                continue
            index_meta = {**expected, "exact_filename": True} if index == self.document_index else expected
            mapping = await self.es.indices.get_mapping(index=index)
            mapped = mapping[index]["mappings"]
            meta = mapped.get("_meta", {})
            if any(meta.get(key) != value for key, value in identity.items()):
                raise ValueError("Elasticsearch 索引的向量模型、维度或服务地址与当前配置不一致，请重新建立索引")
            if index == self.chunk_index and mapped["properties"]["embedding"]["dims"] != self.settings.embedding_dimensions:
                raise ValueError("Elasticsearch 索引向量维度与当前配置不一致，请重新建立索引")
            if meta != index_meta:
                fields = {name: self._text_mapping(mapped["properties"][name])
                          for name in ("filename", "text") if name in layouts[index]}
                if index == self.chunk_index:
                    fields["page_end"] = layouts[index]["page_end"]
                else:
                    fields["filename"] = self._filename_mapping(mapped["properties"]["filename"])
                if any(set(field.get("fields", {})) - mapped["properties"][name].get("fields", {}).keys()
                       for name, field in fields.items() if name != "page_end") or meta.get("keyword_schema") != 2:
                    await self.es.indices.put_mapping(index=index, properties=fields)
                    # 刷新新增多字段的倒排索引。已保存的向量保持不变。
                    updated = await self.es.options(request_timeout=None).update_by_query(index=index, refresh=True)
                    if updated.get("timed_out") or updated.get("failures"):
                        raise ValueError("Elasticsearch 关键词索引更新未完成")
                await self.es.indices.put_mapping(index=index, meta=index_meta)
        for index, found in exists.items():
            if not found:
                index_meta = {**expected, "exact_filename": True} if index == self.document_index else expected
                await self.es.indices.create(index=index, mappings={"_meta": index_meta, "properties": layouts[index]})

    async def add_document(self, document: Document, chunks: list[Chunk], vectors, original: bytes | None):
        async with self.lock:
            if await self.es.exists(index=self.document_index, id=document.id):
                raise ValueError("该文档已在知识库中")
            if len(chunks) != len(vectors):
                raise ValueError("文档分块与向量数量不一致")
            original_path = self.originals_dir / document.id
            if original is not None and await run_in_thread(original_path.exists):
                raise ValueError("文档原文件已存在，请检查存储目录")
            if original is None and not await run_in_thread(original_path.is_file):
                raise ValueError(f"文档原文件不存在：{document.filename}")
            actions = (
                {"_index": self.chunk_index, "_id": chunk.id,
                 "_source": {**chunk.model_dump(), "embedding": vector}}
                for chunk, vector in zip(chunks, vectors, strict=True)
            )
            indexing_started = False
            document_attempted = False
            try:
                if original is not None:
                    await run_in_thread(atomic_bytes, original_path, original)
                indexing_started = True
                await async_bulk(self.es, actions, chunk_size=200, refresh="wait_for")
                document_attempted = True
                await self.es.index(index=self.document_index, id=document.id, document=document.model_dump(), refresh="wait_for")
            except BaseException:
                if indexing_started:
                    try:
                        await self.es.indices.refresh(index=self.chunk_index)
                        await self.es.delete_by_query(index=self.chunk_index, query={"term": {"document_id": document.id}}, refresh=True)
                    except Exception:
                        logger.exception("回滚 Elasticsearch 文档片段失败：%s", document.id)
                if document_attempted:
                    try:
                        await self.es.options(ignore_status=404).delete(index=self.document_index, id=document.id, refresh="wait_for")
                    except Exception:
                        logger.exception("回滚 Elasticsearch 文档记录失败：%s", document.id)
                if original is not None:
                    try:
                        await run_in_thread(original_path.unlink, missing_ok=True)
                    except Exception:
                        logger.exception("回滚文档原文件失败：%s", document.id)
                raise

    async def delete_document(self, document_id: str):
        async with self.lock:
            if not await self.es.exists(index=self.document_index, id=document_id):
                raise KeyError(document_id)
            await self.es.delete_by_query(index=self.chunk_index, query={"term": {"document_id": document_id}}, refresh=True)
            await self.es.delete(index=self.document_index, id=document_id, refresh="wait_for")
            await run_in_thread((self.originals_dir / document_id).unlink, missing_ok=True)

    async def retire_document(self, document: Document):
        # 删除旧版本前保留 Elasticsearch 快照，分批删除失败时恢复原索引。
        async with self.lock:
            query = {"term": {"document_id": document.id}}
            actions = [
                {"_index": self.chunk_index, "_id": hit["_id"], "_source": hit["_source"]}
                async for hit in async_scan(self.es, index=self.chunk_index, query={"query": query})
            ]
            try:
                result = await self.es.delete_by_query(index=self.chunk_index, query=query, refresh=True)
                if result["deleted"] != len(actions) or result.get("timed_out") or result.get("failures"):
                    raise ValueError("旧版本索引删除未完成")
                await self.es.delete(index=self.document_index, id=document.id, refresh="wait_for")
            except Exception:
                await async_bulk(self.es, actions, chunk_size=200, refresh="wait_for")
                await self.es.index(index=self.document_index, id=document.id,
                                    document=document.model_dump(), refresh="wait_for")
                raise
            try:
                await run_in_thread((self.originals_dir / document.id).unlink, missing_ok=True)
            except OSError:
                logger.exception("清理旧版本原文件失败：%s", document.id)

    async def list_documents(self, limit: int = 50, query: str = "", cursor: str | None = None):
        query = query.strip()
        condition = {"match_all": {}}
        if query:
            fields = [f"filename.{name}" for name in self.keyword_fields]
            condition = {"bool": {"should": [{"term": {"id": query}},
                                             {"multi_match": {"query": query, "fields": fields}}], "minimum_should_match": 1}}
        body = {"size": limit + 1, "query": condition, "sort": [{"created_at": "desc"}, {"id": "asc"}]}
        if cursor:
            body["search_after"] = decode_cursor(cursor)
        result = await self.es.search(index=self.document_index, body=body)
        hits = result["hits"]["hits"]
        page = hits[:limit]
        next_cursor = encode_cursor(page[-1]["sort"]) if len(hits) > limit else None
        return [Document.model_validate(item["_source"]) for item in page], next_cursor

    async def find_by_filename(self, filename: str):
        result = await self.es.search(index=self.document_index, size=1, query={"term": {"filename.exact": filename}},
                                      sort=[{"created_at": "desc"}, {"id": "desc"}])
        hits = result["hits"]["hits"]
        return Document.model_validate(hits[0]["_source"]) if hits else None

    async def get_document(self, document_id: str):
        if not await self.es.exists(index=self.document_index, id=document_id):
            return None
        result = await self.es.get(index=self.document_index, id=document_id)
        return Document.model_validate(result["_source"])

    async def get_chunks(self, document_id: str):
        chunks = []
        cursor = None
        while True:
            body = {
                "size": 500, "query": {"term": {"document_id": document_id}},
                "_source": {"excludes": ["embedding"]},
                "sort": [{"ordinal": "asc"}, {"id": "asc"}],
            }
            if cursor:
                body["search_after"] = cursor
            result = await self.es.search(index=self.chunk_index, body=body)
            hits = result["hits"]["hits"]
            chunks.extend(Chunk.model_validate(hit["_source"]) for hit in hits)
            if len(hits) < body["size"]:
                return chunks
            cursor = hits[-1]["sort"]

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
            "query": {"multi_match": {"query": query, "fields": [
                *(f"filename.{name}^2" for name in self.keyword_fields),
                *(f"text.{name}" for name in self.keyword_fields),
            ]}},
        })
        return self._hits(result)

    async def vector_search(self, vector: list[float], limit: int):
        result = await self.es.search(index=self.chunk_index, body={
            "size": limit, "_source": {"excludes": ["embedding"]},
            "knn": {"field": "embedding", "query_vector": vector, "k": limit,
                    "num_candidates": min(1000, max(100, limit * 5))},
        })
        hits = self._hits(result)
        for hit in hits:
            hit.score = 2 * hit.score - 1
        return hits

    async def close(self):
        await self.es.close()

