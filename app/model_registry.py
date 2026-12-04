import json
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import Settings
from app.stores.local import atomic_json


class ModelProfileData(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    base_url: str = Field(min_length=1, max_length=2048)
    model: str = Field(min_length=1, max_length=200)
    max_output_tokens: int = Field(default=4096, ge=128, le=32768)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "base_url", "model", mode="before")
    @classmethod
    def strip_fields(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value):
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment):
            raise ValueError("接口地址必须是没有账号、密码或查询参数的 HTTP(S) 地址")
        return value.rstrip("/")

    @field_validator("extra_body")
    @classmethod
    def validate_extra_body(cls, value):
        reserved = {"model", "messages", "stream", "temperature", "max_tokens", "max_completion_tokens"}
        if reserved.intersection(value):
            raise ValueError("额外参数不能覆盖模型、消息或标准生成参数")
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("额外参数必须是有效的 JSON 对象") from exc
        if len(encoded) > 10000:
            raise ValueError("额外参数不能超过 10000 字符")
        return value


class ModelProfileInput(ModelProfileData):
    api_key: str | None = Field(default=None, max_length=4096, repr=False)
    clear_api_key: bool = False

    @field_validator("api_key")
    @classmethod
    def strip_api_key(cls, value):
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def validate_key_action(self):
        if self.api_key and self.clear_api_key:
            raise ValueError("不能同时填写并清除密钥")
        return self


class ModelProfile(ModelProfileData):
    id: str = Field(min_length=1, max_length=80)
    api_key: str = Field(default="", repr=False)

    def public(self, default_id: str):
        return {
            "id": self.id, "name": self.name, "base_url": self.base_url,
            "model": self.model, "max_output_tokens": self.max_output_tokens, "extra_body": self.extra_body,
            "has_api_key": bool(self.api_key), "is_default": self.id == default_id,
        }


class RegistryState(BaseModel):
    default_id: str
    profiles: list[ModelProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_profiles(self):
        ids = [profile.id for profile in self.profiles]
        if len(ids) != len(set(ids)) or self.default_id not in ids:
            raise ValueError("模型配置中的默认模型或编号无效")
        return self


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.path = settings.data_dir / "model_profiles.json"
        if self.path.exists():
            self.state = RegistryState.model_validate_json(self.path.read_text(encoding="utf-8"))
        else:
            default = ModelProfile(
                id="qwen-default", name="Qwen3", base_url=settings.qwen_base_url,
                model=settings.qwen_model, api_key=settings.qwen_api_key,
                extra_body=settings.qwen_extra_body,
            )
            self.state = RegistryState(default_id=default.id, profiles=[default])

    def _save(self, profiles: list[ModelProfile], default_id: str):
        state = RegistryState(default_id=default_id, profiles=profiles)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.path, state.model_dump())
        self.state = state

    def list(self):
        return {"default_id": self.state.default_id,
                "items": [profile.public(self.state.default_id) for profile in self.state.profiles]}

    def get(self, profile_id: str | None = None):
        selected_id = profile_id if profile_id is not None else self.state.default_id
        for profile in self.state.profiles:
            if profile.id == selected_id:
                return profile.model_copy(deep=True)
        raise KeyError(selected_id)

    def create(self, data: ModelProfileInput):
        if data.clear_api_key:
            raise ValueError("新模型没有需要清除的密钥")
        if len(self.state.profiles) >= 100:
            raise ValueError("最多保存 100 个模型")
        profile = ModelProfile(id=uuid4().hex, **data.model_dump(exclude={"clear_api_key", "api_key"}),
                               api_key=data.api_key or "")
        self._save([*self.state.profiles, profile], self.state.default_id)
        return profile.public(self.state.default_id)

    def update(self, profile_id: str, data: ModelProfileInput):
        current = self.get(profile_id)
        if data.base_url != current.base_url and current.api_key and not (data.api_key or data.clear_api_key):
            raise ValueError("修改接口地址时，请重新填写密钥或选择清除原密钥")
        api_key = "" if data.clear_api_key else data.api_key or current.api_key
        updated = ModelProfile(id=profile_id, api_key=api_key,
                               **data.model_dump(exclude={"clear_api_key", "api_key"}))
        profiles = [updated if profile.id == profile_id else profile for profile in self.state.profiles]
        self._save(profiles, self.state.default_id)
        return updated.public(self.state.default_id)

    def set_default(self, profile_id: str):
        profile = self.get(profile_id)
        self._save(self.state.profiles, profile_id)
        return profile.public(profile_id)

    def delete(self, profile_id: str):
        self.get(profile_id)
        if profile_id == self.state.default_id:
            raise ValueError("请先将其他模型设为默认模型")
        self._save([profile for profile in self.state.profiles if profile.id != profile_id], self.state.default_id)

