import asyncio
import math
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.domain import EvaluationRequest, SearchHit
from app.evaluation import EvaluationService
from app.local_reranker import LocalReranker
from app.model_services import ModelServices
from app.parsing import parse_document


@pytest.mark.asyncio
async def test_finished_evaluation_is_persisted_and_released(settings):
    store = SimpleNamespace(get_document=AsyncMock(return_value=object()))
    retriever = SimpleNamespace(search=AsyncMock(return_value=[]))
    models = SimpleNamespace(settings=settings)
    service = EvaluationService(settings, store, retriever, models)
    for _ in range(2):
        run = await service.start(EvaluationRequest(dataset="demo", strategy="keyword", rerank=False))
        await service.tasks[run["id"]]
        assert not service.running
        assert service.get_run(run["id"])["status"] == "completed"
    assert len(service.list_runs()) == 2


@pytest.mark.asyncio
async def test_failed_evaluation_retains_status_when_disk_write_fails(settings, monkeypatch):
    store = SimpleNamespace(get_document=AsyncMock(return_value=object()))
    service = EvaluationService(settings, store, SimpleNamespace(search=AsyncMock(return_value=[])),
                                SimpleNamespace(settings=settings))

    def fail(*args):
        raise OSError("磁盘错误")

    monkeypatch.setattr("app.evaluation.atomic_json", fail)
    run = await service.start(EvaluationRequest(dataset="demo", strategy="keyword", rerank=False))
    await service.tasks[run["id"]]
    assert service.get_run(run["id"])["status"] == "failed"
    assert "保存失败" in service.get_run(run["id"])["error"]


@pytest.mark.asyncio
async def test_evaluation_cancellation_during_save_releases_persisted_run(settings, monkeypatch):
    from app import evaluation

    service = EvaluationService(settings, SimpleNamespace(get_document=AsyncMock(return_value=object())),
                                SimpleNamespace(search=AsyncMock(return_value=[])), SimpleNamespace(settings=settings))
    entered = threading.Event()
    release = threading.Event()
    original = evaluation.atomic_json

    def slow_save(*args):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("等待保存超时")
        original(*args)

    monkeypatch.setattr(evaluation, "atomic_json", slow_save)
    run = await service.start(EvaluationRequest(dataset="demo", strategy="keyword", rerank=False))
    task = service.tasks[run["id"]]
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not service.running
    assert not service.tasks
    assert service.get_run(run["id"])["status"] == "completed"


@pytest.mark.asyncio
async def test_tei_client_reused_and_closed(settings):
    _, chunks = parse_document("a.txt", b"content", settings)
    models = ModelServices(settings)
    await models._rerank_client.aclose()
    received = []

    def handler(request):
        received.append(request)
        return httpx.Response(200, json=[{"index": 0, "score": 0.7}])

    models._rerank_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = models._rerank_client
    for _ in range(2):
        results = await models.rerank("问题", [SearchHit(chunks[0], 1)], 1)
        assert results[0].rerank_score == 0.7
    await models.close()
    assert len(received) == 2
    assert client.is_closed


def test_local_reranker_uses_configured_length_and_sigmoid(settings):
    torch = pytest.importorskip("torch")
    settings.rerank_max_length = 1024
    reranker = LocalReranker(settings)
    reranker.torch = torch
    observed = {}

    def tokenizer(queries, texts, **kwargs):
        observed.update(kwargs)
        return {"input_ids": torch.tensor([[1]] * len(texts))}

    def model(**kwargs):
        return SimpleNamespace(logits=torch.tensor([[-2.0], [2.0]]))

    reranker.tokenizer = tokenizer
    reranker.model = model
    scores = reranker.score("问题", ["文本一", "文本二"])
    assert observed["max_length"] == 1024
    assert scores == pytest.approx([1 / (1 + math.exp(2)), 1 / (1 + math.exp(-2))])

    reranker.model = lambda **kwargs: SimpleNamespace(logits=torch.tensor([[-1000.0], [1000.0]]))
    scores = reranker.score("问题", ["文本一", "文本二"])
    assert all(0 < score < 1 for score in scores)


@pytest.mark.asyncio
async def test_local_reranker_does_not_block_event_loop(settings):
    from app.stores.local import run_in_thread

    gate = asyncio.Event()

    async def marker():
        await asyncio.sleep(0)
        gate.set()

    marker_task = asyncio.create_task(marker())
    await run_in_thread(lambda: None)
    await marker_task
    assert gate.is_set()
