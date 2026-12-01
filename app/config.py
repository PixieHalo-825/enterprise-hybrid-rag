import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_mode: Literal["local", "enterprise"] = "local"
    data_dir: Path = Path("data")
    app_access_key: str = ""
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen3-32b"
    qwen_api_key: str = ""
    qwen_extra_body: dict = Field(default_factory=lambda: {"enable_thinking": False})
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "text-embedding-v4"
    embedding_api_key: str = ""
    embedding_dimensions: int = Field(default=1024, ge=1, le=4096)
    embedding_batch_size: int = Field(default=10, ge=1, le=2048)
    embedding_query_instruction: str = ""
    embedding_backend: Literal["openai", "local"] = "openai"
    embedding_model_path: Path = Path("data/models/bge-m3")
    embedding_device: Literal["auto", "cpu", "cuda"] = "auto"
    embedding_max_length: int = Field(default=1024, ge=128, le=8192)
    embedding_pooling: Literal["cls", "mean"] = "cls"
    embedding_identity_hash: str = ""
    rerank_backend: Literal["tei", "local"] = "tei"
    rerank_url: str = "http://127.0.0.1:8081/rerank"
    rerank_api_key: str = ""
    rerank_enabled: bool = True
    rerank_model_path: Path = Path("data/models/bge-reranker-v2-m3")
    rerank_device: Literal["cpu", "cuda"] = "cpu"
    rerank_max_length: int = Field(default=1024, ge=128, le=4096)
    elasticsearch_url: str = "http://127.0.0.1:9200"
    elasticsearch_username: str = ""
    elasticsearch_password: str = ""
    redis_url: str = "redis://127.0.0.1:6379/0"
    langfuse_enabled: bool = False
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    chunk_size: int = Field(default=800, ge=100, le=3000)
    chunk_overlap: int = Field(default=120, ge=0, le=500)
    es_analyzer: Literal["cjk", "ik_max_word", "ik_smart"] = "cjk"
    rerank_score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    vector_score_threshold: float = Field(default=0.0, ge=-1.0, le=1.0)
    max_chunks_per_document: int = Field(default=0, ge=0, le=20)
    evaluation_concurrency: int = Field(default=4, ge=1, le=20)
    candidate_count: int = Field(default=30, ge=5, le=200)
    result_count: int = Field(default=5, ge=1, le=20)
    keyword_weight: float = Field(default=0.55, ge=0, le=1)
    rrf_constant: int = Field(default=60, ge=1)
    recent_turns: int = Field(default=4, ge=1, le=20)
    memory_ttl_seconds: int = Field(default=604800, ge=60)
    memory_char_budget: int = Field(default=3000, ge=200)
    context_char_budget: int = Field(default=7000, ge=500)
    max_upload_mb: int = Field(default=25, ge=1, le=200)

    @model_validator(mode="after")
    def validate_configuration(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("文档分块重叠长度必须小于分块长度")
        if self.app_mode == "enterprise" and not self.app_access_key:
            raise ValueError("企业模式必须配置 APP_ACCESS_KEY")
        if self.langfuse_enabled and not (self.langfuse_public_key and self.langfuse_secret_key):
            raise ValueError("启用 Langfuse 时必须配置公钥和密钥")
        return self

    def embedding_endpoint_hash(self) -> str:
        if self.embedding_identity_hash:
            return self.embedding_identity_hash
        endpoint = self.embedding_base_url.strip().rstrip("/")
        return hashlib.sha256(endpoint.encode("utf-8")).hexdigest()


@lru_cache
def get_settings() -> Settings:
    return Settings()

