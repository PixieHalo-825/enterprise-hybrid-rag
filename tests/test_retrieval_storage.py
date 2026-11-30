import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

import app.stores.local as local_module
from app.domain import SearchHit
from app.parsing import parse_document
from app.retrieval import Retriever
from app.stores.local import LocalStore


@pytest.mark.asyncio
async def test_local_store_search_pagination_and_reopen(settings):
    store = LocalStore(settings)
    await store.initialize()
    document, chunks = parse_document("保险.txt", "雇主责任险保障员工事故".encode(), settings)
    await store.add_document(document, chunks, [[1, 0, 0, 0] for _ in chunks], b"original")
    other, other_chunks = parse_document("贷款.txt", "企业贷款信用审查".encode(), settings)
    await store.add_document(other, other_chunks, [[0, 1, 0, 0] for _ in other_chunks], b"other")
    assert (await store.keyword_search("雇主责任险", 5))[0].chunk.document_id == document.id
    assert (await store.vector_search([1, 0, 0, 0], 5))[0].chunk.document_id == document.id
    first, cursor = await store.list_documents(limit=1)
    second, end = await store.list_documents(limit=1, cursor=cursor)
    assert first[0].id != second[0].id
    assert end is None
    reopened = LocalStore(settings)
    await reopened.initialize()
    assert (await reopened.stats())["documents"] == 2
    await reopened.delete_document(document.id)
    assert await reopened.get_document(document.id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_step", ["vector", "original", "index", "document", "memory"])
async def test_failed_writes_leave_no_partial_local_document(settings, monkeypatch, failure_step):
    store = LocalStore(settings)
    await store.initialize()
    document, chunks = parse_document("a.txt", b"searchable text", settings)
    original_json = local_module.atomic_json
    original_add = store._add_memory

    def fail_json(path, payload):
        original_json(path, payload)
        if failure_step == "index" and path.parent == store.hash_dir:
            raise OSError("模拟索引写入失败")
        if failure_step == "document" and path.parent == store.documents_dir:
            raise OSError("模拟文档写入失败")

    def fail_original(path, payload):
        local_module.atomic_bytes_original(path, payload)
        raise OSError("模拟原文写入失败")

    def fail_memory(*args):
        original_add(*args)
        raise OSError("模拟内存写入失败")

    def fail_vector(*args, **kwargs):
        raise OSError("模拟向量写入失败")

    if failure_step == "vector":
        monkeypatch.setattr(local_module.np, "save", fail_vector)
    elif failure_step == "original":
        monkeypatch.setattr(local_module, "atomic_bytes_original", local_module.atomic_bytes, raising=False)
        monkeypatch.setattr(local_module, "atomic_bytes", fail_original)
    elif failure_step in {"index", "document"}:
        monkeypatch.setattr(local_module, "atomic_json", fail_json)
    else:
        monkeypatch.setattr(store, "_add_memory", fail_memory)
    with pytest.raises(OSError):
        await store.add_document(document, chunks, [[1, 0, 0, 0] for _ in chunks], b"original")
    assert (await store.stats()) == {"documents": 0, "chunks": 0}
    assert not any(path.is_file() for path in store.root.rglob("*"))
    reopened = LocalStore(settings)
    await reopened.initialize()
    assert (await reopened.stats())["documents"] == 0


@pytest.mark.asyncio
async def test_search_remains_available_while_document_is_written(settings, monkeypatch):
    store = LocalStore(settings)
    existing, existing_chunks = parse_document("existing.txt", b"existing searchable text", settings)
    await store.add_document(existing, existing_chunks, [[1, 0, 0, 0]], b"existing")
    document, chunks = parse_document("new.txt", b"new searchable text", settings)
    entered = threading.Event()
    release = threading.Event()
    original = store._add_document

    def slow_add(*args):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("等待写入超时")
        original(*args)

    monkeypatch.setattr(store, "_add_document", slow_add)
    writing = asyncio.create_task(store.add_document(document, chunks, [[0, 1, 0, 0]], b"new"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        keyword, vector = await asyncio.wait_for(asyncio.gather(
            store.keyword_search("existing", 5), store.vector_search([1, 0, 0, 0], 5),
        ), timeout=2)
        assert keyword[0].chunk.document_id == existing.id
        assert vector[0].chunk.document_id == existing.id
    finally:
        release.set()
        await writing
    assert (await store.stats())["documents"] == 2


@pytest.mark.asyncio
async def test_cancelled_local_write_holds_writer_lock_until_rollback(settings, monkeypatch):
    store = LocalStore(settings)
    document, chunks = parse_document("a.txt", b"searchable", settings)
    entered = threading.Event()
    release = threading.Event()
    original = store._add_document

    def slow_add(*args):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("等待写入超时")
        original(*args)

    monkeypatch.setattr(store, "_add_document", slow_add)
    writing = asyncio.create_task(store.add_document(document, chunks, [[1, 0, 0, 0]], b"searchable"))
    assert await asyncio.to_thread(entered.wait, 3)
    writing.cancel()
    duplicate = asyncio.create_task(store.add_document(document, chunks, [[1, 0, 0, 0]], b"searchable"))
    await asyncio.sleep(0.05)
    assert not duplicate.done()
    assert (await store.stats())["documents"] == 0
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await writing
    await duplicate
    assert (await store.stats())["documents"] == 1
    reopened = LocalStore(settings)
    await reopened.initialize()
    assert (await reopened.stats())["documents"] == 1


@pytest.mark.asyncio
async def test_hybrid_rrf_combines_keyword_and_vector_rank(settings):
    first, first_chunks = parse_document("a.txt", b"first", settings)
    second, second_chunks = parse_document("b.txt", b"second", settings)
    store = type("Store", (), {})()
    store.keyword_search = AsyncMock(return_value=[SearchHit(first_chunks[0], 1), SearchHit(second_chunks[0], 1)])
    store.vector_search = AsyncMock(return_value=[SearchHit(second_chunks[0], 1)])
    models = type("Models", (), {})()
    models.embed_query = AsyncMock(return_value=[1, 0, 0, 0])
    hits = await Retriever(settings, store, models).search("q", rerank=False)
    assert hits[0].chunk.document_id == second.id
    assert hits[0].keyword_rank == 2
    assert hits[0].vector_rank == 1
    assert hits[1].chunk.document_id == first.id
