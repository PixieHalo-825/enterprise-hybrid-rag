import asyncio
import logging
import shutil
from contextlib import asynccontextmanager
from itertools import islice
from pathlib import Path
from uuid import uuid4

from app.config import Settings
from app.embedding_registry import EmbeddingRegistry
from app.model_services import ModelServices
from app.parsing import parse_document
from app.stores.local import LocalStore, run_in_thread

logger = logging.getLogger("knowledge")


def create_store(settings: Settings, generation: str | None, require_existing: bool = False):
    if settings.app_mode == "local":
        root = settings.data_dir / "local" / "indexes" / generation if generation else None
        if root and require_existing and not all((root / name).is_dir() for name in ("documents", "vectors", "hash-index")):
            raise ValueError("当前向量索引目录不完整，请检查数据目录")
        return LocalStore(settings, index_root=root)
    from app.stores.enterprise import EnterpriseStore

    return EnterpriseStore(settings, generation=generation, require_existing=require_existing)


async def document_batches(store):
    if isinstance(store, LocalStore):
        metadata = store.rebuild_metadata()
        while page := await run_in_thread(lambda: list(islice(metadata, 100))):
            yield page
    else:
        cursor = None
        while True:
            page, cursor = await store.list_documents(limit=100, cursor=cursor)
            yield page
            if not cursor:
                break


async def populate_generation(source, target, models, profile, status, *, from_originals):
    await target.initialize()
    await models.embed_query("向量模型连接测试")
    async for documents in document_batches(source):
        for document in documents:
            if from_originals:
                content = await run_in_thread((source.originals_dir / document.id).read_bytes)
                updated, chunks = await run_in_thread(parse_document, document.filename, content, models.settings, document.id)
                if updated.sha256 != document.sha256:
                    raise ValueError(f"文档原件和已登记的校验值不同：{document.filename}")
                updated = updated.model_copy(update={"created_at": document.created_at})
            else:
                chunks = await source.get_chunks(document.id)
                updated = document.model_copy(update=profile.identity())
            vectors = await models.embed_documents([chunk.text for chunk in chunks])
            await target.add_document(updated, chunks, vectors, None)
            status["completed"] += 1


async def discard_generation(store, generation):
    if isinstance(store, LocalStore):
        # 仅清理程序本次创建的索引代际，原件目录独立存放。
        expected = (store.root / "indexes" / generation).resolve()
        if expected != store.index_root.resolve() or expected.parent != (store.root / "indexes").resolve():
            raise ValueError("不能清理非当前任务创建的索引目录")
        await run_in_thread(shutil.rmtree, expected, ignore_errors=True)
    else:
        for index in (store.document_index, store.chunk_index):
            try:
                await store.es.options(ignore_status=404).indices.delete(index=index)
            except Exception:
                logger.exception("清理未完成的 Elasticsearch 索引失败：%s", index)
    await store.close()


class ReadWriteLock:
    def __init__(self):
        self.condition = asyncio.Condition()
        self.readers = 0
        self.writer = False
        self.waiting_writers = 0

    @asynccontextmanager
    async def read(self):
        async with self.condition:
            await self.condition.wait_for(lambda: not self.writer and not self.waiting_writers)
            self.readers += 1
        try:
            yield
        finally:
            async with self.condition:
                self.readers -= 1
                self.condition.notify_all()

    @asynccontextmanager
    async def write(self):
        async with self.condition:
            self.waiting_writers += 1
            try:
                await self.condition.wait_for(lambda: not self.writer and not self.readers)
                self.writer = True
            finally:
                self.waiting_writers -= 1
                self.condition.notify_all()
        try:
            yield
        finally:
            async with self.condition:
                self.writer = False
                self.condition.notify_all()


class EmbeddingManager:
    def __init__(self, settings: Settings, registry: EmbeddingRegistry, application):
        self.settings = settings
        self.registry = registry
        self.application = application
        self.access = ReadWriteLock()
        self.mutation_lock = asyncio.Lock()
        self.control_lock = asyncio.Lock()
        self.switch_task = None
        self.testing = 0
        self.status = {"status": "idle"}

    def switching(self):
        return bool(self.switch_task and not self.switch_task.done())

    def require_idle(self):
        if self.switching():
            raise ValueError("向量索引正在重建，请等待任务完成")
        if self.testing:
            raise ValueError("向量模型正在测试，请等待测试完成")

    def configured(self, profile):
        if profile.backend == "local":
            return Path(profile.model_path).is_dir()
        return bool(profile.api_key)

    async def test(self, profile_id: str):
        async with self.control_lock:
            self.require_idle()
            profile = self.registry.get(profile_id)
            active = profile.id == self.registry.state.active_id
            self.testing += 1
        models = None
        try:
            models = self.application.state.models if active else ModelServices(profile.apply(self.settings))
            vector = await models.embed_query("向量模型连接测试")
            return {"id": profile.id, "dimensions": len(vector), "status": "ok"}
        finally:
            try:
                if models is not None and not active:
                    await models.close()
            finally:
                async with self.control_lock:
                    self.testing -= 1

    async def start_switch(self, profile_id: str, *, from_originals: bool = False):
        async with self.control_lock:
            self.require_idle()
            profile = self.registry.get(profile_id)
            if profile.id == self.registry.state.active_id and not from_originals:
                raise ValueError("该向量模型已经在使用")
            if self.application.state.evaluation.tasks:
                raise ValueError("请等待评估任务完成后再切换向量模型")
            self.status = {"status": "queued", "profile_id": profile.id, "completed": 0, "total": 0}
            self.switch_task = asyncio.create_task(self._switch(profile, from_originals))
            return dict(self.status)

    async def _commit(self, profile, generation, target_settings, target_store, target_models, committed):
        from app.conversation import ConversationService
        from app.retrieval import Retriever

        state = self.application.state
        retriever = Retriever(target_settings, target_store, state.models)
        conversation = ConversationService(target_settings, target_store, state.memory, retriever, state.models)
        async with self.access.write():
            await run_in_thread(self.registry.activate, profile.id, generation)
            committed["value"] = True
            old_store = state.store
            state.store = target_store
            state.models.settings = target_settings
            state.models._embeddings = target_models._embeddings
            state.models._local_embedding = target_models._local_embedding
            if target_settings.app_mode == "enterprise":
                state.memory.es = target_store.es
            state.retriever = retriever
            state.conversation = conversation
            state.evaluation.store = target_store
            state.evaluation.retriever = retriever
            self.settings = target_settings
            self.status["status"] = "completed"
        try:
            await old_store.close()
        except Exception:
            logger.exception("关闭旧索引连接失败")

    async def _switch(self, profile, from_originals):
        state = self.application.state
        generation = uuid4().hex
        target_settings = profile.apply(self.settings)
        target_store = None
        target_models = None
        committed = {"value": False}
        self.status["status"] = "running"
        try:
            target_store = await run_in_thread(create_store, target_settings, generation)
            target_models = ModelServices(target_settings)
            async with self.mutation_lock:
                old_store = state.store
                self.status["total"] = (await old_store.stats())["documents"]
                await populate_generation(old_store, target_store, target_models, profile, self.status,
                                          from_originals=from_originals)
                commit_task = asyncio.create_task(self._commit(
                    profile, generation, target_settings, target_store, target_models, committed,
                ))
                try:
                    await asyncio.shield(commit_task)
                except asyncio.CancelledError:
                    await commit_task
                    raise
        except asyncio.CancelledError:
            if not committed["value"]:
                self.status.update(status="cancelled", error="服务停止，向量索引重建已取消")
            raise
        except Exception as exc:
            logger.exception("向量索引重建失败")
            if not committed["value"]:
                self.status.update(status="failed", error=str(exc))
        finally:
            if not committed["value"] and target_store is not None:
                await discard_generation(target_store, generation)
            if target_models is not None:
                await target_models.close()

    async def close(self):
        if self.switch_task and not self.switch_task.done():
            self.switch_task.cancel()
            await asyncio.gather(self.switch_task, return_exceptions=True)
