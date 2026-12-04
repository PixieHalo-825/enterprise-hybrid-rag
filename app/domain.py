from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

SESSION_ID_PATTERN = r"^[a-zA-Z0-9-]{8,80}$"


class Document(BaseModel):
    id: str
    filename: str
    sha256: str
    created_at: str
    pages: int
    chunk_count: int
    embedding_model: str
    embedding_dimensions: int
    embedding_endpoint_hash: str
    size_bytes: int
    status: Literal["processing", "ready", "failed"] = "ready"
    error: str | None = None
    skipped_scanned_pages: list[int] = Field(default_factory=list)


class Chunk(BaseModel):
    id: str
    document_id: str
    filename: str
    page: int
    page_end: int | None = None
    ordinal: int
    text: str


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    keyword_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None

    def as_dict(self) -> dict:
        return {
            **self.chunk.model_dump(),
            "score": self.score,
            "keyword_rank": self.keyword_rank,
            "vector_rank": self.vector_rank,
            "rerank_score": self.rerank_score,
        }


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    question: str = Field(min_length=1, max_length=4000)
    model_id: str | None = Field(default=None, min_length=1, max_length=80)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    strategy: Literal["keyword", "vector", "hybrid"] = "hybrid"
    rerank: bool = True
    top_k: int = Field(default=5, ge=1, le=20)


class EvaluationRequest(BaseModel):
    dataset: Literal["demo", "hard", "business"] = "demo"
    strategy: Literal["keyword", "vector", "hybrid"] = "hybrid"
    rerank: bool = True
    top_k: int = Field(default=5, ge=1, le=20)


class GoldenCase(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000)
    relevant_document_ids: list[str] = Field(min_length=1)
    source: Literal["synthetic", "business"]


@dataclass
class MemoryContext:
    recent: list[dict] = field(default_factory=list)
    relevant: list[dict] = field(default_factory=list)

