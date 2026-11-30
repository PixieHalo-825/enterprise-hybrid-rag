import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError
from test_parsing import create_pdf

from app.embedding_manager import ReadWriteLock
from app.model_registry import ModelProfileInput, ModelRegistry
from app.parsing import parse_document
from app.retrieval import Retriever
from app.stores.local import LocalStore


def test_model_registry_redacts_keys_and_protects_url_changes(settings):
    registry = ModelRegistry(settings)
    profile = registry.create(ModelProfileInput(
        name="团队模型", base_url="https://model.example/v1", model="test", api_key="secret-key",
    ))
    assert "secret-key" not in str(profile)
    assert "secret-key" not in str(registry.list())
    with pytest.raises(ValueError, match="重新填写密钥"):
        registry.update(profile["id"], ModelProfileInput(name="模型", base_url="https://other.example", model="test"))
    with pytest.raises(ValidationError):
        ModelProfileInput(name="模型", base_url="https://user:pass@example.com", model="test")


@pytest.mark.asyncio
async def test_auth_and_upload_scanned_pages_are_visible_without_event_loop_block(settings, monkeypatch):
    from app import main

    monkeypatch.setattr(main.settings, "app_access_key", "access-secret")
    content = create_pdf(True)
    entered = threading.Event()
    release = threading.Event()

    def slow_parse(*args):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("解析超时")
        return parse_document(*args)

    monkeypatch.setattr(main, "parse_document", slow_parse)
    store = SimpleNamespace(get_document=AsyncMock(return_value=None), add_document=AsyncMock())
    models = SimpleNamespace(embed_documents=AsyncMock(return_value=[[1, 0, 0, 0]]))
    models.settings = settings
    monkeypatch.setattr(main.app.state, "store", store, raising=False)
    monkeypatch.setattr(main.app.state, "models", models, raising=False)
    monkeypatch.setattr(main.app.state, "embedding_manager", SimpleNamespace(
        mutation_lock=asyncio.Lock(), access=ReadWriteLock(),
    ), raising=False)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unauthenticated = await client.get("/api/documents")
        assert unauthenticated.status_code == 401
        upload = asyncio.create_task(client.post(
            "/api/documents", headers={"X-Access-Key": "access-secret"}, files={"file": ("mixed.pdf", content)},
        ))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            health = await asyncio.wait_for(client.get("/api/health"), timeout=1)
            assert health.status_code == 200
        finally:
            release.set()
        response = await upload
        assert response.status_code == 200
        assert response.json()["skipped_scanned_pages"] == [2]
        store.add_document.assert_awaited_once()


@pytest.mark.asyncio
async def test_upload_keeps_health_and_search_available_during_parse_and_write(settings, monkeypatch):
    from app import main

    settings.app_access_key = ""
    monkeypatch.setattr(main, "settings", settings)
    store = LocalStore(settings)
    await store.initialize()
    existing, chunks = parse_document("existing.txt", b"insurance coverage", settings)
    await store.add_document(existing, chunks, [[1, 0, 0, 0]], b"existing")
    models = SimpleNamespace(embed_documents=AsyncMock(return_value=[[0, 1, 0, 0]]),
                             embed_query=AsyncMock(return_value=[1, 0, 0, 0]), settings=settings)
    monkeypatch.setattr(main.app.state, "store", store, raising=False)
    monkeypatch.setattr(main.app.state, "models", models, raising=False)
    monkeypatch.setattr(main.app.state, "embedding_manager", SimpleNamespace(
        mutation_lock=asyncio.Lock(), access=ReadWriteLock(),
    ), raising=False)
    monkeypatch.setattr(main.app.state, "retriever", Retriever(settings, store, models), raising=False)
    parsing = threading.Event()
    continue_parsing = threading.Event()
    writing = threading.Event()
    continue_writing = threading.Event()
    original_add = store._add_document

    def slow_parse(*args):
        parsing.set()
        if not continue_parsing.wait(5):
            raise RuntimeError("等待解析超时")
        return parse_document(*args)

    def slow_add(*args):
        writing.set()
        if not continue_writing.wait(5):
            raise RuntimeError("等待写入超时")
        return original_add(*args)

    monkeypatch.setattr(main, "parse_document", slow_parse)
    monkeypatch.setattr(store, "_add_document", slow_add)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        upload = asyncio.create_task(client.post("/api/documents", files={"file": ("mixed.pdf", create_pdf(True))}))
        try:
            for entered, release in ((parsing, continue_parsing), (writing, continue_writing)):
                assert await asyncio.to_thread(entered.wait, 3)
                health = await asyncio.wait_for(client.get("/api/health"), timeout=2)
                search = await asyncio.wait_for(client.post("/api/search", json={
                    "query": "insurance", "strategy": "hybrid", "rerank": False, "top_k": 5,
                }), timeout=2)
                assert health.status_code == 200
                assert search.status_code == 200
                assert search.json()["items"][0]["document_id"] == existing.id
                release.set()
        finally:
            continue_parsing.set()
            continue_writing.set()
            response = await upload
        assert response.status_code == 200
        assert response.json()["skipped_scanned_pages"] == [2]
