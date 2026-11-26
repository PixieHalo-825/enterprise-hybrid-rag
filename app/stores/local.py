import asyncio
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from app.config import Settings
from app.domain import Chunk, Document, SearchHit
from app.pagination import decode_cursor, encode_cursor


def tokenize(text: str) -> list[str]:
    result = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", text.lower()):
        if "\u4e00" <= part[0] <= "\u9fff":
            if len(part) == 1:
                result.append(part)
            for size in range(2, min(4, len(part)) + 1):
                result.extend(part[i:i + size] for i in range(len(part) - size + 1))
        else:
            result.append(part)
    return result


def token_hash(token: str) -> str:
    return hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest()


def atomic_json(path: Path, payload):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)


class LocalStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.data_dir / "local"
        self.documents_dir = self.root / "documents"
        self.vectors_dir = self.root / "vectors"
        self.hash_dir = self.root / "hash-index"
        self.originals_dir = self.root / "originals"
        for directory in (self.documents_dir, self.vectors_dir, self.hash_dir, self.originals_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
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
        for path in self.documents_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            document = Document.model_validate(payload["document"])
            if (document.embedding_model != self.settings.embedding_model
                    or document.embedding_dimensions != self.settings.embedding_dimensions
                    or document.embedding_endpoint_hash != self.settings.embedding_endpoint_hash()):
                raise ValueError("已有文档的向量模型、维度或服务地址与当前配置不一致，请重新建立索引")
            chunks = [Chunk.model_validate(item) for item in payload["chunks"]]
            index = json.loads((self.hash_dir / f"{document.id}.json").read_text(encoding="utf-8"))
            vectors = np.load(self.vectors_dir / f"{document.id}.npy", allow_pickle=False)
            if vectors.shape != (len(chunks), self.settings.embedding_dimensions):
                raise ValueError(f"文档 {document.id} 的向量数据不完整")
            self._add_memory(document, chunks, vectors, index)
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

    async def add_document(self, document: Document, chunks: list[Chunk], vectors, original: bytes):
        async with self.lock:
            if document.id in self.documents:
                raise ValueError("该文档已在知识库中")
            matrix = np.asarray(vectors, dtype=np.float32)
            if matrix.shape != (len(chunks), self.settings.embedding_dimensions):
                raise ValueError("文档分块与向量数量不一致")
            index = {
                chunk.id: dict(Counter(token_hash(token) for token in tokenize(f"{chunk.filename} {chunk.text}")))
                for chunk in chunks
            }
            vector_path = self.vectors_dir / f"{document.id}.npy"
            temporary = vector_path.with_name(f".{vector_path.name}.{uuid4().hex}.tmp")
            with temporary.open("wb") as output:
                np.save(output, matrix, allow_pickle=False)
            os.replace(temporary, vector_path)
            (self.originals_dir / document.id).write_bytes(original)
            atomic_json(self.hash_dir / f"{document.id}.json", index)
            atomic_json(self.documents_dir / f"{document.id}.json", {
                "document": document.model_dump(), "chunks": [chunk.model_dump() for chunk in chunks],
            })
            self._add_memory(document, chunks, matrix, index)

    async def delete_document(self, document_id: str):
        async with self.lock:
            if document_id not in self.documents:
                raise KeyError(document_id)
            chunk_ids = self.document_chunks[document_id]
            for chunk_id in chunk_ids:
                for token in set(token_hash(t) for t in tokenize(f"{self.chunks[chunk_id].filename} {self.chunks[chunk_id].text}")):
                    self.postings[token].pop(chunk_id, None)
                    if not self.postings[token]:
                        del self.postings[token]
                del self.chunks[chunk_id]
                del self.lengths[chunk_id]
            del self.documents[document_id]
            del self.vectors[document_id]
            del self.document_chunks[document_id]
            for path in (self.documents_dir / f"{document_id}.json", self.hash_dir / f"{document_id}.json", self.vectors_dir / f"{document_id}.npy", self.originals_dir / document_id):
                path.unlink(missing_ok=True)
            self.matrix_dirty = True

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

    async def get_document(self, document_id: str):
        async with self.lock:
            return self.documents.get(document_id)

    async def original_path(self, document_id: str):
        if not await self.get_document(document_id):
            raise KeyError(document_id)
        return self.originals_dir / document_id

    async def stats(self):
        async with self.lock:
            return {"documents": len(self.documents), "chunks": len(self.chunks)}

    async def keyword_search(self, query: str, limit: int):
        async with self.lock:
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

