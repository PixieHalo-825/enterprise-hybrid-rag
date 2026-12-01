import asyncio
import json
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4
from weakref import WeakValueDictionary

from app.config import Settings
from app.domain import MemoryContext
from app.stores.local import run_in_thread, tokenize


def session_summary(first: dict, last: dict, count: int):
    return {
        "id": first["session_id"], "title": " ".join(first["question"].split())[:100],
        "updated_at": last["created_at"], "turn_count": count,
    }


def newest_first(items: list[dict]):
    return sorted(items, key=lambda item: (item["updated_at"], item["id"]), reverse=True)


class LocalMemory:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.data_dir / "local" / "conversations"
        self.root.mkdir(parents=True, exist_ok=True)
        self.locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def _read(self, session_id: str):
        path = self.root / f"{session_id}.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    async def history(self, session_id: str):
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            return await run_in_thread(self._read, session_id)

    async def recent(self, session_id: str):
        return (await self.history(session_id))[-self.settings.recent_turns:]

    async def context(self, session_id: str, query: str):
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            return await run_in_thread(self._context, session_id, query)

    def _context(self, session_id: str, query: str):
        turns = self._read(session_id)
        recent = turns[-self.settings.recent_turns:]
        older = turns[:-self.settings.recent_turns]
        query_tokens = set(tokenize(query))
        ranked = []
        for turn in older:
            counts = Counter(tokenize(turn["question"] + " " + turn["answer"]))
            score = sum(min(counts[token], 2) for token in query_tokens)
            if score:
                ranked.append((score, turn["created_at"], turn))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return MemoryContext(recent=recent, relevant=[item[2] for item in ranked[:3]])

    async def list_sessions(self):
        paths = await run_in_thread(lambda: list(self.root.glob("*.jsonl")))
        items = []
        for path in paths:
            lock = self.locks.setdefault(path.stem, asyncio.Lock())
            async with lock:
                if item := await run_in_thread(self._summarize, path):
                    items.append(item)
        return newest_first(items)

    def _summarize(self, path):
        with suppress(FileNotFoundError), path.open("rb") as source:
            first = last = None
            count = 0
            for line in source:
                if not line.strip():
                    continue
                if first is None:
                    first = line
                last = line
                count += 1
            if count:
                return session_summary(json.loads(first), json.loads(last), count)
        return None

    async def delete_session(self, session_id: str):
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            try:
                await run_in_thread((self.root / f"{session_id}.jsonl").unlink)
            except FileNotFoundError as exc:
                raise KeyError(session_id) from exc

    async def remember(self, session_id: str, question: str, answer: str, sources: list[dict], model: dict | None):
        turn = {
            "id": uuid4().hex, "session_id": session_id, "question": question,
            "answer": answer, "sources": sources, "model": model, "created_at": datetime.now(UTC).isoformat(),
        }
        lock = self.locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            await run_in_thread(self._append, session_id, turn)
        return turn

    def _append(self, session_id: str, turn: dict):
        with (self.root / f"{session_id}.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(turn, ensure_ascii=False) + "\n")

    async def close(self):
        pass


class EnterpriseMemory:
    index = "knowledge-conversations-v1"

    def __init__(self, settings: Settings, es):
        from redis.asyncio import Redis

        self.settings = settings
        self.es = es
        self.redis = Redis.from_url(settings.redis_url, decode_responses=True)

    async def initialize(self):
        from app.stores.enterprise import chinese_analysis

        await self.redis.ping()
        if not await self.es.indices.exists(index=self.index):
            await self.es.indices.create(index=self.index, body={
                "settings": chinese_analysis(),
                "mappings": {"properties": {
                    "id": {"type": "keyword"}, "session_id": {"type": "keyword"},
                    "question": {"type": "text", "analyzer": "finance_text"},
                    "answer": {"type": "text", "analyzer": "finance_text"},
                    "created_at": {"type": "date"},
                    "sources": {"type": "object", "enabled": False},
                    "model": {"type": "object", "enabled": False},
                }},
            })

    def _key(self, session_id: str):
        return f"knowledge:conversation:{session_id}"

    async def history(self, session_id: str):
        turns = []
        cursor = None
        while True:
            body = {
                "size": 500,
                "query": {"term": {"session_id": session_id}},
                "sort": [{"created_at": "asc"}, {"id": "asc"}],
            }
            if cursor:
                body["search_after"] = cursor
            result = await self.es.search(index=self.index, body=body)
            hits = result["hits"]["hits"]
            turns.extend(item["_source"] for item in hits)
            if len(hits) < body["size"]:
                return turns
            cursor = hits[-1]["sort"]

    async def recent(self, session_id: str):
        values = await self.redis.lrange(self._key(session_id), 0, -1)
        return [json.loads(value) for value in values]

    async def context(self, session_id: str, query: str):
        recent = await self.recent(session_id)
        clauses = {"filter": [{"term": {"session_id": session_id}}],
                   "must": [{"multi_match": {"query": query, "fields": ["question^2", "answer"]}}]}
        if recent:
            clauses["must_not"] = [{"terms": {"id": [turn["id"] for turn in recent]}}]
        result = await self.es.search(index=self.index, body={"size": 3, "query": {"bool": clauses}})
        relevant = [item["_source"] for item in result["hits"]["hits"]]
        return MemoryContext(recent=recent, relevant=relevant)

    async def list_sessions(self):
        items = []
        field = {"session": {"terms": {"field": "session_id"}}}
        composite = {"size": 200, "sources": [field]}
        while True:
            result = await self.es.search(index=self.index, body={
                "size": 0, "aggs": {"sessions": {"composite": composite, "aggs": {
                    "first": {"top_hits": {
                        "size": 1, "sort": [{"created_at": "asc"}, {"id": "asc"}],
                        "_source": ["session_id", "question"],
                    }},
                    "last": {"top_hits": {
                        "size": 1, "sort": [{"created_at": "desc"}, {"id": "desc"}], "_source": ["created_at"],
                    }},
                }}},
            })
            groups = result["aggregations"]["sessions"]
            for group in groups["buckets"]:
                first = group["first"]["hits"]["hits"][0]["_source"]
                last = group["last"]["hits"]["hits"][0]["_source"]
                items.append(session_summary(first, last, group["doc_count"]))
            if not groups.get("after_key") or not groups["buckets"]:
                return newest_first(items)
            composite["after"] = groups["after_key"]

    async def delete_session(self, session_id: str):
        result = await self.es.delete_by_query(index=self.index, query={"term": {"session_id": session_id}}, refresh=True)
        await self.redis.delete(self._key(session_id))
        if not result["deleted"]:
            raise KeyError(session_id)

    async def remember(self, session_id: str, question: str, answer: str, sources: list[dict], model: dict | None):
        turn = {
            "id": uuid4().hex, "session_id": session_id, "question": question,
            "answer": answer, "sources": sources, "model": model, "created_at": datetime.now(UTC).isoformat(),
        }
        await self.es.index(index=self.index, id=turn["id"], document=turn, refresh="wait_for")
        value = json.dumps(turn, ensure_ascii=False)
        async with self.redis.pipeline(transaction=True) as pipeline:
            pipeline.rpush(self._key(session_id), value)
            pipeline.ltrim(self._key(session_id), -self.settings.recent_turns, -1)
            pipeline.expire(self._key(session_id), self.settings.memory_ttl_seconds)
            await pipeline.execute()
        return turn

    async def close(self):
        await self.redis.aclose()

