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
