import asyncio
import gc
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.conversation import ConversationService
from app.domain import MemoryContext, SearchHit
from app.memory import EnterpriseMemory, LocalMemory
from app.parsing import parse_document


@pytest.mark.asyncio
async def test_out_of_range_citations_do_not_discard_answer(settings, caplog):
    _, chunks = parse_document("a.txt", b"content", settings)
    profile = SimpleNamespace(id="model-1", name="模型", model="m")
    models = SimpleNamespace(
        registry=SimpleNamespace(get=lambda _: profile),
        chat=lambda _: object(),
        complete=AsyncMock(return_value=("根据资料 [1]，年份是 [2025]。", {})),
    )
    memory = LocalMemory(settings)
    store = SimpleNamespace(stats=AsyncMock(return_value={"documents": 1}))
    hits = [SearchHit(chunks[0], 1)]
    retriever = SimpleNamespace(candidates=AsyncMock(return_value=hits), finish=AsyncMock(return_value=hits))
    service = ConversationService(settings, store, memory, retriever, models)
    result = await service.ask("session-0001", "问题")
    assert result["valid_citations"] == [1]
    assert result["invalid_citations"] == [2025]
    assert result["answer"] == "根据资料 [1]，年份是 [2025]。"
    assert len(result["sources"]) == 1
    assert (await memory.history("session-0001"))[0]["answer"] == result["answer"]
    assert "越界引用" in caplog.text
    for index in range(40):
        await service.ask(f"session-{index:04d}", "问题")
    gc.collect()
    assert len(service.locks) == 0
    assert len(memory.locks) == 0


@pytest.mark.asyncio
async def test_session_locks_serialize_concurrent_requests(settings):
    memory = LocalMemory(settings)
    await asyncio.gather(*(memory.remember("same-session", f"问题{n}", "答", [], None) for n in range(20)))
    turns = await memory.history("same-session")
    assert len(turns) == 20
    assert len({turn["question"] for turn in turns}) == 20
    assert len(await memory.recent("same-session")) == settings.recent_turns


class FakeRedis:
    def __init__(self):
        self.values = []

    async def lrange(self, key, start, end):
        return self.values

    def pipeline(self, transaction):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def rpush(self, key, value):
        self.values.append(value)

    def ltrim(self, key, start, end):
        self.values = self.values[start:]

    def expire(self, key, seconds):
        return None

    async def execute(self):
        return None

    async def aclose(self):
        return None


class FakeES:
    def __init__(self):
        self.turns = []
        self.refreshes = []

    async def index(self, *, index, id, document, refresh):
        self.refreshes.append(refresh)
        self.turns.append(document)

    async def search(self, *, index, body):
        query = body["query"]
        if "term" in query:
            session_id = query["term"]["session_id"]
            turns = sorted((item for item in self.turns if item["session_id"] == session_id),
                           key=lambda item: (item["created_at"], item["id"]))
            if "search_after" in body:
                after = tuple(body["search_after"])
                turns = [item for item in turns if (item["created_at"], item["id"]) > after]
            selected = turns[:body["size"]]
            return {"hits": {"hits": [{"_source": item, "sort": [item["created_at"], item["id"]]} for item in selected]}}
        excluded = set(query["bool"].get("must_not", [{"terms": {"id": []}}])[0]["terms"]["id"])
        session_id = query["bool"]["filter"][0]["term"]["session_id"]
        items = [item for item in self.turns if item["session_id"] == session_id and item["id"] not in excluded]
        return {"hits": {"hits": [{"_source": item} for item in items[:body["size"]]]}}


@pytest.mark.asyncio
async def test_enterprise_history_keeps_full_session_and_recent_is_bounded(settings):
    memory = EnterpriseMemory(settings, FakeES())
    await memory.redis.aclose()
    memory.redis = FakeRedis()
    for number in range(7):
        await memory.remember("session-0001", f"问题{number}", "答", [], None)
    assert len(await memory.history("session-0001")) == 7
    assert len(await memory.recent("session-0001")) == settings.recent_turns
    context = await memory.context("session-0001", "问题")
    assert isinstance(context, MemoryContext)
    assert not {item["id"] for item in context.recent} & {item["id"] for item in context.relevant}
    assert memory.es.refreshes == ["wait_for"] * 7


@pytest.mark.asyncio
async def test_enterprise_history_paginates_past_500(settings):
    es = FakeES()
    es.turns = [{"id": f"{number:04d}", "session_id": "session-0001", "created_at": f"2025-{number:04d}"}
                for number in range(1001)]
    memory = EnterpriseMemory(settings, es)
    try:
        turns = await memory.history("session-0001")
        assert len(turns) == 1001
        assert len({turn["id"] for turn in turns}) == 1001
    finally:
        await memory.close()
