from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.parsing import parse_document
from app.stores.enterprise import EnterpriseStore


@pytest.mark.asyncio
async def test_enterprise_rollback_preserves_original_failure_and_removes_file(settings, monkeypatch):
    store = EnterpriseStore(settings)
    await store.es.close()
    store.es = SimpleNamespace(
        exists=AsyncMock(return_value=False),
        indices=SimpleNamespace(refresh=AsyncMock(side_effect=RuntimeError("回滚失败"))),
        delete_by_query=AsyncMock(),
    )

    async def failed_bulk(*args, **kwargs):
        raise RuntimeError("原始写入失败")

    monkeypatch.setattr("app.stores.enterprise.async_bulk", failed_bulk)
    document, chunks = parse_document("a.txt", b"content", settings)
    with pytest.raises(RuntimeError, match="原始写入失败"):
        await store.add_document(document, chunks, [[1, 0, 0, 0]], b"content")
    assert not (store.originals_dir / document.id).exists()


@pytest.mark.asyncio
async def test_enterprise_rolls_back_partially_written_document(settings, monkeypatch):
    store = EnterpriseStore(settings)
    await store.es.close()
    delete = AsyncMock()
    store.es = SimpleNamespace(
        exists=AsyncMock(return_value=False),
        index=AsyncMock(side_effect=RuntimeError("文档索引失败")),
        indices=SimpleNamespace(refresh=AsyncMock()),
        delete_by_query=AsyncMock(),
        options=lambda **kwargs: SimpleNamespace(delete=delete),
    )
    monkeypatch.setattr("app.stores.enterprise.async_bulk", AsyncMock())
    document, chunks = parse_document("a.txt", b"content", settings)
    with pytest.raises(RuntimeError, match="文档索引失败"):
        await store.add_document(document, chunks, [[1, 0, 0, 0]], b"content")
    store.es.delete_by_query.assert_awaited_once()
    delete.assert_awaited_once()
    assert not (store.originals_dir / document.id).exists()


@pytest.mark.asyncio
async def test_enterprise_filename_mapping_upgrades_only_document_index(settings):
    store = EnterpriseStore(settings)
    await store.es.close()
    meta = {"embedding_model": settings.embedding_model, "embedding_dimensions": 4,
            "embedding_endpoint_hash": settings.embedding_endpoint_hash(),
            "keyword_schema": 2, "keyword_analyzer": settings.es_analyzer}
    mappings = {
        store.document_index: {"filename": store._text_mapping()},
        store.chunk_index: {"filename": store._text_mapping(), "text": store._text_mapping(), "embedding": {"dims": 4}},
    }

    async def mapping(*, index):
        return {index: {"mappings": {"_meta": meta, "properties": mappings[index]}}}

    update = AsyncMock(return_value={})
    put_mapping = AsyncMock()
    store.es = SimpleNamespace(info=AsyncMock(), options=lambda **_: SimpleNamespace(update_by_query=update),
                               indices=SimpleNamespace(exists=AsyncMock(return_value=True), get_mapping=mapping,
                                                       put_mapping=put_mapping))
    await store.initialize()
    update.assert_awaited_once_with(index=store.document_index, refresh=True)
    properties = put_mapping.await_args_list[0].kwargs["properties"]
    assert properties["filename"]["fields"]["exact"] == {"type": "keyword"}
    assert all(call.kwargs["index"] == store.document_index for call in put_mapping.await_args_list)


@pytest.mark.asyncio
async def test_enterprise_overwrite_retirement_restores_deleted_chunks(settings, monkeypatch):
    store = EnterpriseStore(settings)
    await store.es.close()
    doc, chunks = parse_document("policy.txt", b"insurance terms", settings)
    old_original = store.originals_dir / doc.id
    old_original.write_bytes(b"insurance terms")
    source = {**chunks[0].model_dump(), "embedding": [1, 0, 0, 0]}

    async def scan(*args, **kwargs):
        yield {"_id": chunks[0].id, "_source": source}

    monkeypatch.setattr("app.stores.enterprise.async_scan", scan)
    bulk = AsyncMock()
    monkeypatch.setattr("app.stores.enterprise.async_bulk", bulk)
    store.es = SimpleNamespace(delete_by_query=AsyncMock(return_value={"deleted": 1, "failures": []}),
                               delete=AsyncMock(side_effect=RuntimeError("删除旧记录失败")), index=AsyncMock())
    with pytest.raises(RuntimeError, match="删除旧记录失败"):
        await store.retire_document(doc)
    assert bulk.await_args.args[1] == [{"_index": store.chunk_index, "_id": chunks[0].id, "_source": source}]
    assert store.es.index.await_args.kwargs["document"]["id"] == doc.id
    assert old_original.read_bytes() == b"insurance terms"
    store.es.delete.side_effect = None
    await store.retire_document(doc)
    assert not old_original.exists()
