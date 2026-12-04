import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio

from app import main
from app.embedding_manager import create_store
from app.embedding_registry import EmbeddingRegistry
from app.model_services import ModelServices
from app.parsing import parse_document
from scripts.reindex import rebuild


@pytest_asyncio.fixture
async def client(settings, monkeypatch):
    monkeypatch.setattr(main, "settings", settings)
    settings.rerank_enabled = False
    settings.embedding_api_key = "fixture-embedding"
    settings.qwen_api_key = "fixture-chat"

    async def embed(self, texts):
        return [[1, *([0] * (self.settings.embedding_dimensions - 1))] for _ in texts]

    monkeypatch.setattr(ModelServices, "embed_documents", embed)
    monkeypatch.setattr(ModelServices, "embed_query", lambda self, query: embed_one(self, query, embed))
    async with main.lifespan(main.app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test",
    ) as client:
        yield client


async def embed_one(models, query, embed):
    return (await embed(models, [query]))[0]


@pytest.mark.asyncio
async def test_overwrite_keeps_previous_version_on_failure(client, monkeypatch):
    async def upload(filename, content, replace_id=None):
        params = {"replace_id": replace_id} if replace_id else None
        response = await client.post("/api/documents", params=params, files={"file": (filename, content)})
        assert response.status_code == 202
        await main.app.state.ingestion.queue.join()
        return response.json()["id"]

    old_id = await upload("policy.txt", b"insurance original policy")
    assert (await client.get(f"/api/documents/{old_id}/file")).content == b"insurance original policy"
    failed_id = await upload("policy.txt", b"\xff")
    failed = (await client.get("/api/documents")).json()["ingestion"][0]
    assert failed["id"] == failed_id and failed["status"] == "failed" and "UTF-8" in failed["error"]
    assert (await client.delete(f"/api/documents/{failed_id}")).status_code == 200

    store = main.app.state.store
    with monkeypatch.context() as patch:
        patch.setattr(store, "retire_document", AsyncMock(side_effect=OSError("cannot retire old version")))
        abandoned_id = await upload("policy.txt", b"replacement vehicle warranty")
        assert (await client.get(f"/api/documents/{abandoned_id}/file")).status_code == 404
        assert not (store.originals_dir / abandoned_id).exists()
        assert (await client.get(f"/api/documents/{old_id}/file")).content == b"insurance original policy"
        search = await client.post("/api/search", json={"query": "insurance", "strategy": "keyword", "rerank": False})
        assert search.json()["items"][0]["document_id"] == old_id

    replaced_id = await upload("policy.txt", b"replacement policy")
    renamed_id = await upload("policy-new.txt", b"renewal policy", replace_id=replaced_id)
    listing = (await client.get("/api/documents")).json()
    assert [(row["id"], row["status"]) for row in listing["items"]] == [(renamed_id, "ready")]
    assert (await client.get(f"/api/documents/{old_id}/file")).status_code == 404
    assert (await client.get(f"/api/documents/{renamed_id}/file")).content == b"renewal policy"
    assert not list(main.app.state.ingestion.directory.glob("*.upload"))


@pytest.mark.asyncio
async def test_offline_rebuild_uses_original_with_new_dimensions(settings, monkeypatch):
    registry = EmbeddingRegistry(settings)
    registry.initialize()
    source = create_store(registry.get().apply(settings), None)
    await source.initialize()
    original = ("A little insurance coverage text. " * 25).encode()
    document, chunks = parse_document("coverage.txt", original, settings)
    await source.add_document(document, chunks, [[1, 0, 0, 0] for _ in chunks], original)
    new = settings.model_copy(update={"embedding_model": "model-five", "embedding_dimensions": 5,
                                      "chunk_size": 120, "chunk_overlap": 15})

    async def embedding(self, texts):
        return [[0, 1, 0, 0, 0] for _ in texts]

    monkeypatch.setattr(ModelServices, "embed_documents", embedding)
    monkeypatch.setattr(ModelServices, "embed_query", lambda self, query: embed_one(self, query, embedding))
    assert await rebuild(new, registry, registry.from_settings(new)) == 1
    loaded = EmbeddingRegistry(new)
    current = create_store(loaded.get().apply(new), loaded.state.index_generation, require_existing=True)
    await current.initialize()
    updated = await current.get_document(document.id)
    assert updated.embedding_dimensions == 5
    assert updated.created_at == document.created_at
    assert updated.chunk_count > document.chunk_count
    assert (await current.original_path(document.id)).read_bytes() == original
    assert (await current.vector_search([0, 1, 0, 0, 0], 1))[0].chunk.document_id == document.id


@pytest.mark.asyncio
async def test_answer_tracing_and_sse_metrics(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=main.logger.name)
    state = main.app.state
    document, chunks = parse_document("coverage.txt", b"insurance policy evidence", main.settings)
    await state.store.add_document(document, chunks, [[1, 0, 0, 0]], b"insurance policy evidence")
    span = Mock()
    langfuse = SimpleNamespace(start_as_current_observation=Mock(return_value=nullcontext(span)),
                               create_trace_id=Mock(return_value="a" * 32))
    monkeypatch.setattr(state.models, "langfuse", lambda: langfuse)
    monkeypatch.setattr(state.models, "complete", AsyncMock(return_value=("The policy covers this [1]", {})))

    async def generation(*args):
        yield "The policy ", {}
        yield "covers this [1]", {"output_tokens": 4}

    monkeypatch.setattr(state.models, "stream_complete", generation)
    request = {"question": "insurance policy", "session_id": "session-coverage"}
    for streaming in (False, True):
        request_id = f"qa-{'stream' if streaming else 'json'}"
        path = "/api/chat/stream" if streaming else "/api/chat"
        response = await client.post(path, json=request, headers={"X-Request-ID": request_id})
        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == request_id
        if streaming:
            events = {lines[0][7:]: json.loads(lines[1][6:]) for entry in response.text.strip().split("\n\n")
                          if (lines := entry.splitlines())}
            assert {"stage", "sources", "delta", "done"} <= events.keys()
            body = events["done"]
            assert body["timings_ms"]["ttft_ms"] >= 0
        else:
            body = response.json()
            assert body["timings_ms"]["ttft_ms"] is None
        assert body["request_id"] == request_id
        assert body["valid_citations"] == [1]
        timings = body["timings_ms"]
        assert all(timings[key] >= 0 for key in ("rewrite_ms", "keyword_ms", "vector_ms", "rerank_ms", "total_ms"))
        reported = span.update.call_args.kwargs["metadata"]
        assert reported["request_id"] == request_id and reported["keyword_ms"] == timings["keyword_ms"]
    assert "chat.completed" in caplog.text
    assert (await client.get("/api/sessions")).json()["items"][0]["id"] == "session-coverage"
    assert len((await client.get("/api/sessions/session-coverage")).json()["turns"]) == 2
    assert (await client.delete("/api/sessions/session-coverage")).status_code == 200


@pytest.mark.asyncio
async def test_readiness_reports_dependencies_without_exposing_keys(client, monkeypatch):
    assert (await client.get("/api/health")).status_code == 200
    assert (await client.get("/api/ready")).status_code == 200
    monkeypatch.setattr(main.settings, "app_mode", "enterprise")
    fake_es = SimpleNamespace(cluster=SimpleNamespace(health=AsyncMock(return_value={"status": "yellow"})))
    fake_redis = SimpleNamespace(ping=AsyncMock(return_value=False))

    class Context:
        def __init__(self, target):
            self.target = target

        async def __aenter__(self):
            return self.target

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(main, "AsyncElasticsearch", lambda *args, **kwargs: Context(fake_es))
    monkeypatch.setattr(main.Redis, "from_url", lambda *args: Context(fake_redis))
    degraded = await client.get("/api/ready")
    assert degraded.status_code == 503
    assert degraded.json()["checks"]["elasticsearch"]["ok"]
    assert not degraded.json()["checks"]["redis"]["ok"]
    assert "fixture-" not in degraded.text
    fake_redis.ping.return_value = True
    assert (await client.get("/api/ready")).status_code == 200


@pytest.mark.asyncio
async def test_business_dataset_import_and_evaluation(client):
    content = b"insurance coverage test"
    uploaded = await client.post("/api/documents", files={"file": ("policy.txt", content)})
    state = main.app.state
    await state.ingestion.queue.join()
    case = {"id": "case-1", "question": "insurance coverage", "source": "business",
            "relevant_document_ids": [uploaded.json()["id"]]}
    payload = json.dumps(case).encode()
    assert (await client.post("/api/evaluations/datasets/business", files={"file": ("cases.jsonl", payload)})).json() == {"count": 1}
    assert len((await client.get("/api/evaluations/datasets/business")).json()["items"]) == 1
    datasets = (await client.get("/api/evaluations/datasets")).json()["items"]
    assert {row["id"]: row["count"] for row in datasets}["business"] == 1
    response = await client.post("/api/evaluations/runs", json={"dataset": "business", "strategy": "keyword", "rerank": False})
    run_id = response.json()["id"]
    await state.evaluation.tasks[run_id]
    result = (await client.get(f"/api/evaluations/runs/{run_id}")).json()
    assert result["status"] == "completed"
    assert result["metrics"]["mrr"] == 1
    assert (await client.get("/api/evaluations/runs")).json()["items"][0]["id"] == run_id
