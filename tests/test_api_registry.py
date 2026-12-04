import asyncio
import threading

import httpx
import pytest
from pydantic import ValidationError
from test_parsing import create_pdf

from app.model_registry import ModelProfileInput, ModelRegistry
from app.parsing import parse_document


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
async def test_upload_returns_before_parsing_and_keeps_search_available(settings, monkeypatch):
    from app import ingestion, main
    from app.model_services import ModelServices

    settings.app_access_key = "access-secret"
    monkeypatch.setattr(main, "settings", settings)
    entered = threading.Event()
    release = threading.Event()

    def slow_parse(*args):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("解析超时")
        return parse_document(*args)

    async def embed(self, texts):
        return [[1, 0, 0, 0] for _ in texts]

    monkeypatch.setattr(ingestion, "parse_document", slow_parse)
    monkeypatch.setattr(ModelServices, "embed_documents", embed)
    headers = {"X-Access-Key": "access-secret"}
    async with main.lifespan(main.app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test",
    ) as client:
        state = main.app.state
        existing, chunks = parse_document("existing.txt", b"insurance coverage", settings)
        await state.store.add_document(existing, chunks, [[1, 0, 0, 0]], b"insurance coverage")
        assert (await client.get("/api/documents")).status_code == 401
        try:
            response = await asyncio.wait_for(client.post(
                "/api/documents", headers=headers, files={"file": ("mixed.pdf", create_pdf(True))},
            ), timeout=3)
            assert response.status_code == 202
            assert response.json()["status"] == "processing"
            assert await asyncio.to_thread(entered.wait, 3)
            assert (await client.get("/api/health")).status_code == 200
            listing = (await client.get("/api/documents", headers=headers)).json()
            assert listing["ingestion"][0]["status"] == "processing"
            search = await client.post("/api/search", headers=headers, json={
                "query": "insurance", "strategy": "keyword", "rerank": False, "top_k": 5,
            })
            assert search.json()["items"][0]["document_id"] == existing.id
        finally:
            release.set()
        await state.ingestion.queue.join()
        listing = (await client.get("/api/documents", headers=headers)).json()
        assert not listing["processing"]
        uploaded = next(item for item in listing["items"] if item["id"] == response.json()["id"])
        assert uploaded["status"] == "ready"
        assert uploaded["skipped_scanned_pages"] == [2]
