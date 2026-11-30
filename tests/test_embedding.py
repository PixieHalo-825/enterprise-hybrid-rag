import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.embedding_manager import EmbeddingManager, create_store
from app.embedding_registry import EmbeddingProfileInput, EmbeddingRegistry
from app.model_services import ModelServices
from app.parsing import parse_document
from app.retrieval import Retriever


def test_missing_active_generation_fails_closed(settings):
    with pytest.raises(ValueError, match="索引目录不完整"):
        create_store(settings, "a" * 32, require_existing=True)


def test_registry_hides_key_and_rejects_unconfirmed_url_changes(settings):
    registry = EmbeddingRegistry(settings)
    profile = registry.save(EmbeddingProfileInput(
        name="向量接口", backend="openai", model="example", dimensions=4,
        base_url="https://example.com/v1", api_key="secret-value",
    ))
    assert "secret-value" not in str(registry.list())
    with pytest.raises(ValueError, match="重新填写密钥"):
        registry.save(EmbeddingProfileInput(
            name="向量接口", backend="openai", model="example", dimensions=4,
            base_url="https://different.example/v1",
        ), profile["id"])


@pytest.mark.asyncio
async def test_local_encoder_checks_dimensions_and_query_prefix(settings, monkeypatch):
    from app.local_embedding import LocalEmbedding

    captured = []

    def encode(self, texts):
        captured.extend(texts)
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(LocalEmbedding, "encode", encode)
    local = settings.model_copy(update={"embedding_backend": "local", "embedding_query_instruction": "查询"})
    models = ModelServices(local)
    try:
        assert await models.embed_query("保险") == [1, 0, 0, 0]
        assert captured == ["查询\n保险"]
    finally:
        await models.close()


@pytest.mark.asyncio
async def test_rebuild_preserves_original_and_survives_restart(settings, monkeypatch):
    registry = EmbeddingRegistry(settings)
    original_settings = registry.get().apply(settings)
    store = create_store(original_settings, None)
    await store.initialize()
    document, chunks = parse_document("example.txt", "雇主责任险保障说明".encode(), original_settings)
    await store.add_document(document, chunks, [[1, 0, 0, 0]], b"original")
    profile = registry.save(EmbeddingProfileInput(
        name="新模型", backend="local", model="other", dimensions=4, model_path=str(settings.data_dir),
    ))
    entered = asyncio.Event()
    resume = asyncio.Event()
    mutation_entered = asyncio.Event()

    async def embed_query(self, query):
        return [0, 1, 0, 0]

    async def embed_documents(self, texts):
        entered.set()
        await resume.wait()
        return [[0, 1, 0, 0] for _ in texts]

    monkeypatch.setattr(ModelServices, "embed_query", embed_query)
    monkeypatch.setattr(ModelServices, "embed_documents", embed_documents)
    models = ModelServices(original_settings)
    retriever = Retriever(original_settings, store, models)
    application = SimpleNamespace(state=SimpleNamespace(
        store=store, models=models, memory=SimpleNamespace(), retriever=retriever,
        evaluation=SimpleNamespace(tasks={}, store=store, retriever=retriever),
    ))
    manager = EmbeddingManager(original_settings, registry, application)
    await manager.start_switch(profile["id"])
    await asyncio.wait_for(entered.wait(), timeout=5)
    async def mutation():
        async with manager.mutation_lock:
            mutation_entered.set()

    mutation_task = asyncio.create_task(mutation())
    await asyncio.sleep(0)
    assert not mutation_entered.is_set()
    async with manager.access.read():
        assert (await store.stats())["documents"] == 1
        assert (await store.keyword_search("雇主责任险", 5))[0].chunk.document_id == document.id
    resume.set()
    await manager.switch_task
    await mutation_task
    assert mutation_entered.is_set()
    assert manager.status["status"] == "completed"
    assert (await application.state.store.stats())["chunks"] == len(chunks)
    assert (await application.state.store.original_path(document.id)).read_bytes() == b"original"
    restored_registry = EmbeddingRegistry(settings)
    restored_settings = restored_registry.get().apply(settings)
    restored_store = create_store(restored_settings, restored_registry.state.index_generation, require_existing=True)
    await restored_store.initialize()
    assert (await restored_store.get_document(document.id)).embedding_model == "other"
    assert (await restored_store.vector_search([0, 1, 0, 0], 5))[0].chunk.document_id == document.id
    await models.close()


@pytest.mark.asyncio
async def test_failed_rebuild_keeps_old_index(settings, monkeypatch):
    registry = EmbeddingRegistry(settings)
    original_settings = registry.get().apply(settings)
    store = create_store(original_settings, None)
    await store.initialize()
    document, chunks = parse_document("example.txt", b"insurance coverage", original_settings)
    await store.add_document(document, chunks, [[1, 0, 0, 0]], b"original")
    profile = registry.save(EmbeddingProfileInput(
        name="坏模型", backend="local", model="broken", dimensions=4, model_path=str(settings.data_dir),
    ))

    async def fail(self, query):
        raise ValueError("模型不可用")

    monkeypatch.setattr(ModelServices, "embed_query", fail)
    models = ModelServices(original_settings)
    application = SimpleNamespace(state=SimpleNamespace(
        store=store, models=models, evaluation=SimpleNamespace(tasks={}),
    ))
    manager = EmbeddingManager(original_settings, registry, application)
    await manager.start_switch(profile["id"])
    await manager.switch_task
    assert manager.status["status"] == "failed"
    assert registry.state.active_id == "configured"
    assert application.state.store is store
    assert (await store.original_path(document.id)).read_bytes() == b"original"
    assert not list((settings.data_dir / "local" / "indexes").iterdir())
    await models.close()


@pytest.mark.asyncio
async def test_cancellation_during_commit_keeps_activated_index(settings, monkeypatch):
    registry = EmbeddingRegistry(settings)
    original_settings = registry.get().apply(settings)
    store = create_store(original_settings, None)
    await store.initialize()
    document, chunks = parse_document("example.txt", b"insurance coverage", original_settings)
    await store.add_document(document, chunks, [[1, 0, 0, 0]], b"original")
    profile = registry.save(EmbeddingProfileInput(
        name="新模型", backend="local", model="other", dimensions=4, model_path=str(settings.data_dir),
    ))
    started = threading.Event()
    resume = threading.Event()
    activate = registry.activate

    def slow_activate(*args):
        started.set()
        if not resume.wait(5):
            raise RuntimeError("等待提交超时")
        activate(*args)

    async def embed_query(self, query):
        return [0, 1, 0, 0]

    async def embed_documents(self, texts):
        return [[0, 1, 0, 0] for _ in texts]

    monkeypatch.setattr(registry, "activate", slow_activate)
    monkeypatch.setattr(ModelServices, "embed_query", embed_query)
    monkeypatch.setattr(ModelServices, "embed_documents", embed_documents)
    models = ModelServices(original_settings)
    retriever = Retriever(original_settings, store, models)
    application = SimpleNamespace(state=SimpleNamespace(
        store=store, models=models, memory=SimpleNamespace(), retriever=retriever,
        evaluation=SimpleNamespace(tasks={}, store=store, retriever=retriever),
    ))
    manager = EmbeddingManager(original_settings, registry, application)
    await manager.start_switch(profile["id"])
    try:
        assert await asyncio.to_thread(started.wait, 3)
        manager.switch_task.cancel()
    finally:
        resume.set()
    await asyncio.gather(manager.switch_task, return_exceptions=True)
    assert manager.status["status"] == "completed"
    restored_registry = EmbeddingRegistry(settings)
    restored = create_store(restored_registry.get().apply(settings), restored_registry.state.index_generation, True)
    await restored.initialize()
    assert (await restored.get_document(document.id)).embedding_model == "other"
    await models.close()


@pytest.mark.asyncio
async def test_commit_updates_enterprise_memory(settings, monkeypatch):
    registry = EmbeddingRegistry(settings)
    profile = registry.save(EmbeddingProfileInput(
        name="新模型", backend="local", model="other", dimensions=4, model_path=str(settings.data_dir),
    ))
    started = threading.Event()
    resume = threading.Event()
    activate = registry.activate

    def slow_activate(*args):
        started.set()
        if not resume.wait(5):
            raise RuntimeError("等待提交超时")
        activate(*args)

    monkeypatch.setattr(registry, "activate", slow_activate)
    old_store = SimpleNamespace(close=AsyncMock())
    target_store = SimpleNamespace(es=object(), close=AsyncMock())
    target_models = SimpleNamespace(_embeddings=None, _local_embedding=object())
    models = SimpleNamespace()
    memory = SimpleNamespace(es=object())
    application = SimpleNamespace(state=SimpleNamespace(
        store=old_store, models=models, memory=memory, evaluation=SimpleNamespace(),
    ))
    manager = EmbeddingManager(settings, registry, application)
    target_settings = registry.get(profile["id"]).apply(settings).model_copy(update={"app_mode": "enterprise"})
    committed = {"value": False}
    commit = asyncio.create_task(manager._commit(
        registry.get(profile["id"]), "a" * 32, target_settings, target_store, target_models, committed,
    ))
    try:
        assert await asyncio.to_thread(started.wait, 3)
    finally:
        resume.set()
    await commit
    assert committed["value"]
    assert memory.es is target_store.es
    assert registry.state.index_generation == "a" * 32
    old_store.close.assert_awaited_once()
