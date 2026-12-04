import hashlib
import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import Settings
from app.stores.local import atomic_json


class EmbeddingProfileInput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    backend: Literal["local", "openai"]
    model: str = Field(min_length=1, max_length=200)
    dimensions: int = Field(ge=1, le=4096)
    model_path: str = Field(default="", max_length=2048)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    max_length: int = Field(default=1024, ge=128, le=8192)
    pooling: Literal["cls", "mean"] = "cls"
    base_url: str = Field(default="", max_length=2048)
    api_key: str | None = Field(default=None, max_length=4096, repr=False)
    clear_api_key: bool = False
    batch_size: int = Field(default=4, ge=1, le=2048)
    query_instruction: str = Field(default="", max_length=1000)

    @field_validator("name", "model", "model_path", "base_url", "api_key", mode="before")
    @classmethod
    def strip_fields(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_backend(self):
        if self.api_key and self.clear_api_key:
            raise ValueError("不能同时填写并清除密钥")
        if self.backend == "local" and not self.model_path:
            raise ValueError("请填写本地向量模型目录")
        if self.backend == "openai":
            parsed = urlsplit(self.base_url)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or parsed.username is not None or parsed.password is not None
                    or parsed.query or parsed.fragment):
                raise ValueError("向量接口地址必须是没有账号、密码或查询参数的 HTTP(S) 地址")
            self.base_url = self.base_url.rstrip("/")
        return self


class EmbeddingProfile(EmbeddingProfileInput):
    id: str = Field(pattern=r"^[a-zA-Z0-9-]{1,80}$")
    api_key: str = Field(default="", repr=False)

    def identity(self):
        if self.backend == "openai":
            endpoint = self.base_url
        else:
            endpoint = json.dumps({
                "backend": self.backend, "model_path": str(Path(self.model_path).resolve()),
                "max_length": self.max_length, "pooling": self.pooling,
                "query_instruction": self.query_instruction,
            }, sort_keys=True, ensure_ascii=False)
        return {
            "embedding_model": self.model,
            "embedding_dimensions": self.dimensions,
            "embedding_endpoint_hash": hashlib.sha256(endpoint.encode("utf-8")).hexdigest(),
        }

    def apply(self, settings: Settings):
        values = {
            "embedding_backend": self.backend, "embedding_model": self.model,
            "embedding_dimensions": self.dimensions, "embedding_base_url": self.base_url,
            "embedding_api_key": self.api_key, "embedding_model_path": Path(self.model_path or "."),
            "embedding_device": self.device, "embedding_max_length": self.max_length,
            "embedding_pooling": self.pooling, "embedding_batch_size": self.batch_size,
            "embedding_query_instruction": self.query_instruction,
            "embedding_identity_hash": self.identity()["embedding_endpoint_hash"],
        }
        return settings.model_copy(update=values)

    def public(self, active_id: str):
        data = self.model_dump(exclude={"api_key", "clear_api_key"})
        data["has_api_key"] = bool(self.api_key)
        data["is_active"] = self.id == active_id
        return data


class EmbeddingRegistryState(BaseModel):
    active_id: str
    profiles: list[EmbeddingProfile] = Field(min_length=1)
    index_generation: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")

    @model_validator(mode="after")
    def validate_profiles(self):
        ids = [profile.id for profile in self.profiles]
        if len(ids) != len(set(ids)) or self.active_id not in ids:
            raise ValueError("向量模型配置中的当前模型或编号无效")
        return self


class EmbeddingRegistry:
    def __init__(self, settings: Settings):
        self.path = settings.data_dir / "embedding_profiles.json"
        if self.path.exists():
            self.state = EmbeddingRegistryState.model_validate_json(self.path.read_text(encoding="utf-8"))
        else:
            local = EmbeddingProfile(
                id="bge-m3", name="本地 BGE-M3", backend="local", model="BAAI/bge-m3",
                dimensions=1024, model_path=str(settings.data_dir / "models" / "bge-m3"),
            )
            configured = self.from_settings(settings)
            profiles = [configured]
            if configured.identity() != local.identity():
                profiles.append(local)
            self.state = EmbeddingRegistryState(active_id=configured.id, profiles=profiles)

    @staticmethod
    def from_settings(settings):
        return EmbeddingProfile(
            id="configured", name="当前向量模型", backend=settings.embedding_backend,
            model=settings.embedding_model, dimensions=settings.embedding_dimensions,
            model_path=str(settings.embedding_model_path), device=settings.embedding_device,
            max_length=settings.embedding_max_length, pooling=settings.embedding_pooling,
            base_url=settings.embedding_base_url, api_key=settings.embedding_api_key,
            batch_size=settings.embedding_batch_size, query_instruction=settings.embedding_query_instruction,
        )

    def _save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.path, state.model_dump())
        self.state = state

    def initialize(self):
        if not self.path.exists():
            self._save(self.state)

    def get(self, profile_id: str | None = None):
        selected = profile_id or self.state.active_id
        for profile in self.state.profiles:
            if profile.id == selected:
                return profile.model_copy(deep=True)
        raise KeyError(selected)

    def list(self):
        return {"active_id": self.state.active_id,
                "items": [profile.public(self.state.active_id) for profile in self.state.profiles]}

    def save(self, data: EmbeddingProfileInput, profile_id: str | None = None):
        current = self.get(profile_id) if profile_id else None
        if profile_id == self.state.active_id:
            raise ValueError("请先切换到其他向量模型，再编辑当前模型")
        if (current and current.backend == "openai" and data.backend == "local"
                and current.api_key and not data.clear_api_key):
            raise ValueError("更换运行方式时，请选择清除已保存的接口密钥")
        if (current and data.backend == "openai" and current.backend == "openai"
                and data.base_url != current.base_url and current.api_key
                and not (data.api_key or data.clear_api_key)):
            raise ValueError("修改接口地址时，请重新填写密钥或选择清除原密钥")
        key = "" if data.clear_api_key else (data.api_key or (current.api_key if current else ""))
        if data.backend == "local":
            key = ""
        profile = EmbeddingProfile(id=profile_id or uuid4().hex, api_key=key,
                                   **data.model_dump(exclude={"api_key", "clear_api_key"}))
        profiles = [item for item in self.state.profiles if item.id != profile.id] + [profile]
        if len(profiles) > 100:
            raise ValueError("最多保存 100 个向量模型")
        self._save(EmbeddingRegistryState(active_id=self.state.active_id, profiles=profiles,
                                          index_generation=self.state.index_generation))
        return profile.public(self.state.active_id)

    def activate(self, profile_id: str, generation: str):
        self.activate_profile(self.get(profile_id), generation)

    def activate_profile(self, profile: EmbeddingProfile, generation: str):
        profiles = [item for item in self.state.profiles if item.id != profile.id] + [profile]
        self._save(EmbeddingRegistryState(active_id=profile.id, profiles=profiles, index_generation=generation))

    def delete(self, profile_id: str):
        self.get(profile_id)
        if profile_id == self.state.active_id:
            raise ValueError("请先切换到其他向量模型，再删除当前模型")
        self._save(EmbeddingRegistryState(active_id=self.state.active_id,
                                          profiles=[item for item in self.state.profiles if item.id != profile_id],
                                          index_generation=self.state.index_generation))
