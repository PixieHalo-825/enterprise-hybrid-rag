import asyncio
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

import jieba
import numpy as np

from app.config import Settings
from app.domain import Chunk, Document, SearchHit
from app.pagination import decode_cursor, encode_cursor

logger = logging.getLogger("knowledge")


KEYWORD_INDEX_VERSION = 2
STOP_WORDS = frozenset(["的", "了", "在", "与", "有", "是", "为", "和", "或", "对", "请", "问", "a", "an", "the", "of", "and", "to", "for", "in", "is"])


def tokenize(text: str) -> list[str]:
    tokens = []
    for part in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        if "\u3400" <= part[0] <= "\u9fff":
            tokens.extend(word for word in jieba.cut_for_search(part) if word not in STOP_WORDS)
        elif part not in STOP_WORDS:
            tokens.append(part)
    return tokens


def token_hash(token: str) -> str:
    return hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest()


def keyword_index(chunks: list[Chunk]):
    return {
        chunk.id: dict(Counter(token_hash(token) for token in tokenize(f"{chunk.filename} {chunk.text}")))
        for chunk in chunks
    }


def atomic_json(path: Path, payload):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_bytes(path: Path, content: bytes):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


async def run_in_thread(function, *args, **kwargs):
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class LocalStore:
    def __init__(self, settings: Settings, index_root: Path | None = None):
        self.settings = settings
        self.root = settings.data_dir / "local"
        self.index_root = index_root or self.root
        self.documents_dir = self.index_root / "documents"
        self.vectors_dir = self.index_root / "vectors"
        self.hash_dir = self.index_root / "hash-index"
        self.originals_dir = self.root / "originals"
        for directory in (self.documents_dir, self.vectors_dir, self.hash_dir, self.originals_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.write_lock = asyncio.Lock()
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.postings = defaultdict(dict)
        self.lengths: dict[str, int] = {}
        self.vectors: dict[str, np.ndarray] = {}
        self.document_chunks: dict[str, list[str]] = {}
        self.vector_ids: list[str] = []
        self.matrix = np.empty((0, settings.embedding_dimensions), dtype=np.float32)
        self.matrix_dirty = False

    async def initialize(self):
        await run_in_thread(self._initialize)

    def _initialize(self):
        for path in self.documents_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            document = Document.model_validate(payload["document"])
            if (document.embedding_model != self.settings.embedding_model
                    or document.embedding_dimensions != self.settings.embedding_dimensions
                    or document.embedding_endpoint_hash != self.settings.embedding_endpoint_hash()):
                raise ValueError("已有文档的向量模型、维度或服务地址与当前配置不一致，请重新建立索引")
            chunks = [Chunk.model_validate(item) for item in payload["chunks"]]
            index_path = self.hash_dir / f"{document.id}.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            vectors = np.load(self.vectors_dir / f"{document.id}.npy", allow_pickle=False)
            if vectors.shape != (len(chunks), self.settings.embedding_dimensions):
                raise ValueError(f"文档 {document.id} 的向量数据不完整")
            if index.get("version") != KEYWORD_INDEX_VERSION:
                # 仅重建关键词倒排，不改变已生成的向量。
                index = {"version": KEYWORD_INDEX_VERSION, "postings": keyword_index(chunks)}
                atomic_json(index_path, index)
            self._add_memory(document, chunks, vectors, index["postings"])
        self._rebuild_matrix()

    def _add_memory(self, document, chunks, vectors, index):
        self.documents[document.id] = document
        self.vectors[document.id] = np.asarray(vectors, dtype=np.float32)
        self.document_chunks[document.id] = [chunk.id for chunk in sorted(chunks, key=lambda chunk: chunk.ordinal)]
        self.matrix_dirty = True
        for chunk in chunks:
            self.chunks[chunk.id] = chunk
            terms = index[chunk.id]
            self.lengths[chunk.id] = sum(terms.values())
            for token, frequency in terms.items():
                self.postings[token][chunk.id] = frequency

    def _rebuild_matrix(self):
        self.vector_ids = []
        parts = []
        for document_id, vectors in self.vectors.items():
            self.vector_ids.extend(self.document_chunks[document_id])
            parts.append(vectors)
        if parts:
            matrix = np.vstack(parts).astype(np.float32, copy=False)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if np.any(norms == 0) or not np.isfinite(norms).all():
                raise ValueError("索引中存在无效向量")
            self.matrix = matrix / norms
        else:
            self.matrix = np.empty((0, self.settings.embedding_dimensions), dtype=np.float32)
        self.matrix_dirty = False

    async def add_document(self, document: Document, chunks: list[Chunk], vectors, original: bytes | None):
        async with self.write_lock:
            async with self.lock:
                if document.id in self.documents:
                    raise ValueError("该文档已在知识库中")
            staged = {}
            try:
                await run_in_thread(self._add_document, document, chunks, vectors, original, staged)
                async with self.lock:
                    try:
                        await run_in_thread(self._add_memory, document, chunks, staged["matrix"], staged["index"])
                    except BaseException:
                        try:
                            await run_in_thread(self._remove_memory, document.id, chunks, staged["index"])
                        except Exception:
                            logger.exception("回滚内存索引失败：%s", document.id)
                        raise
            except BaseException:
                if "paths" in staged:
                    await run_in_thread(self._remove_files, staged["paths"])
                raise

    def _add_document(self, document: Document, chunks: list[Chunk], vectors, original: bytes | None, staged: dict):
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.shape != (len(chunks), self.settings.embedding_dimensions):
            raise ValueError("文档分块与向量数量不一致")
        if not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise ValueError("文档向量无效")
        index = keyword_index(chunks)
        vector_path = self.vectors_dir / f"{document.id}.npy"
        original_path = self.originals_dir / document.id
        index_path = self.hash_dir / f"{document.id}.json"
        document_path = self.documents_dir / f"{document.id}.json"
        paths = (vector_path, index_path, document_path)
        if original is not None:
            paths = (*paths, original_path)
        elif not original_path.is_file():
            raise ValueError(f"文档原文件不存在：{document.filename}")
        if any(path.exists() for path in paths):
            raise ValueError("文档索引文件已存在，请检查存储目录")
        temporary = vector_path.with_name(f".{vector_path.name}.{uuid4().hex}.tmp")
        staged.update(matrix=matrix, index=index, paths=(*paths, temporary))
        with temporary.open("wb") as output:
            np.save(output, matrix, allow_pickle=False)
        os.replace(temporary, vector_path)
        if original is not None:
            atomic_bytes(original_path, original)
        atomic_json(index_path, {"version": KEYWORD_INDEX_VERSION, "postings": index})
        atomic_json(document_path, {
            "document": document.model_dump(), "chunks": [chunk.model_dump() for chunk in chunks],
        })

    def _remove_files(self, paths):
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.exception("回滚文档索引文件失败：%s", path)

    def _remove_memory(self, document_id: str, chunks: list[Chunk], index: dict):
        for chunk in chunks:
            for token in index[chunk.id]:
                postings = self.postings.get(token)
                if postings is not None:
                    postings.pop(chunk.id, None)
                    if not postings:
                        del self.postings[token]
            self.chunks.pop(chunk.id, None)
            self.lengths.pop(chunk.id, None)
        self.documents.pop(document_id, None)
        self.vectors.pop(document_id, None)
        self.document_chunks.pop(document_id, None)
        self.matrix_dirty = True

    async def delete_document(self, document_id: str):
        async with self.write_lock, self.lock:
            await run_in_thread(self._delete_document, document_id)

    async def retire_document(self, document: Document):
        await self.delete_document(document.id)

    def _delete_document(self, document_id: str):
        if document_id not in self.documents:
            raise KeyError(document_id)
        chunks = [self.chunks[chunk_id] for chunk_id in self.document_chunks[document_id]]
        index = keyword_index(chunks)
        (self.documents_dir / f"{document_id}.json").unlink()
        self._remove_memory(document_id, chunks, index)
        self._remove_files((self.hash_dir / f"{document_id}.json", self.vectors_dir / f"{document_id}.npy",
                            self.originals_dir / document_id))

    async def list_documents(self, limit: int = 50, query: str = "", cursor: str | None = None):
        async with self.lock:
            needle = query.strip().lower()
            documents = [item for item in self.documents.values() if needle in item.filename.lower() or needle in item.id]
            documents.sort(key=lambda item: item.id)
            documents.sort(key=lambda item: item.created_at, reverse=True)
            if cursor:
                created_at, document_id = decode_cursor(cursor)
                if not isinstance(created_at, str):
                    raise ValueError("文档分页位置无效")
                documents = [item for item in documents if item.created_at < created_at or (item.created_at == created_at and item.id > document_id)]
            page = documents[:limit]
            next_cursor = encode_cursor([page[-1].created_at, page[-1].id]) if len(documents) > limit else None
            return page, next_cursor

    async def find_by_filename(self, filename: str):
        async with self.lock:
            return max((doc for doc in self.documents.values() if doc.filename == filename),
                       key=lambda doc: (doc.created_at, doc.id), default=None)

    def rebuild_metadata(self):
        for path in sorted(self.documents_dir.glob("*.json")):
            yield Document.model_validate(json.loads(path.read_text(encoding="utf-8"))["document"])

    async def get_document(self, document_id: str):
        async with self.lock:
            return self.documents.get(document_id)

    async def get_chunks(self, document_id: str):
        async with self.lock:
            return [self.chunks[chunk_id] for chunk_id in self.document_chunks[document_id]]

    async def original_path(self, document_id: str):
        if not await self.get_document(document_id):
            raise KeyError(document_id)
        return self.originals_dir / document_id

    async def stats(self):
        async with self.lock:
            return {"documents": len(self.documents), "chunks": len(self.chunks)}

    async def keyword_search(self, query: str, limit: int):
        async with self.lock:
            return await run_in_thread(self._keyword_search, query, limit)

    def _keyword_search(self, query: str, limit: int):
        count = len(self.chunks)
        if count == 0:
            return []
        average_length = sum(self.lengths.values()) / count
        scores = defaultdict(float)
        for token in {token_hash(item) for item in tokenize(query)}:
            postings = self.postings.get(token, {})
            if not postings:
                continue
            inverse_frequency = math.log(1 + (count - len(postings) + 0.5) / (len(postings) + 0.5))
            for chunk_id, frequency in postings.items():
                length = self.lengths[chunk_id]
                denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * length / average_length)
                scores[chunk_id] += inverse_frequency * frequency * 2.5 / denominator
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [SearchHit(chunk=self.chunks[chunk_id], score=score) for chunk_id, score in ranked]

    async def vector_search(self, vector: list[float], limit: int):
        async with self.lock:
            return await run_in_thread(self._vector_search, vector, limit)

    def _vector_search(self, vector: list[float], limit: int):
        if self.matrix_dirty:
            self._rebuild_matrix()
        if not self.vector_ids:
            return []
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("查询向量无效")
        scores = self.matrix @ (query / norm)
        indices = np.argsort(-scores, kind="stable")[:limit]
        return [SearchHit(chunk=self.chunks[self.vector_ids[i]], score=float(scores[i])) for i in indices]

    async def close(self):
        pass

