import asyncio
import json
import logging
from datetime import UTC, datetime
from uuid import uuid4

from app.domain import Document
from app.parsing import parse_document, validate_upload
from app.stores.local import LocalStore, atomic_bytes, atomic_json, run_in_thread

logger = logging.getLogger("knowledge")


class Ingestion:
    def __init__(self, settings, state):
        self.settings = settings
        self.state = state
        self.directory = settings.data_dir / settings.app_mode / "ingestion"
        self.manifest = self.directory / "jobs.json"
        self.jobs = {}
        self.queue = asyncio.Queue(maxsize=32)
        self.lock = asyncio.Lock()
        self.worker = None

    def _load(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.manifest.exists():
            return json.loads(self.manifest.read_text(encoding="utf-8"))
        return {}

    async def _save(self, jobs):
        await run_in_thread(atomic_json, self.manifest, jobs)
        self.jobs = jobs

    async def start(self):
        jobs = await run_in_thread(self._load)
        for job_id, job in list(jobs.items()):
            if job["status"] == "processing":
                if await self.state.store.get_document(job_id):
                    jobs.pop(job_id)
                else:
                    job.update(status="failed", error="服务在入库完成前停止，请重新上传")
        await self._save(jobs)
        await run_in_thread(self._clear_spool)
        self.worker = asyncio.create_task(self._work())

    def _clear_spool(self):
        for path in self.directory.glob("doc-*.upload"):
            path.unlink()

    def list(self, query):
        needle = query.strip().lower()
        return [job for job in reversed(list(self.jobs.values()))
                if needle in job["filename"].lower() or needle in job["id"]]

    async def submit(self, filename, content, replace_id):
        filename = validate_upload(filename, len(content), self.settings)
        active = self.state.models.settings
        document_id = f"doc-{uuid4().hex}"
        job = Document(id=document_id, filename=filename, sha256="", created_at=datetime.now(UTC).isoformat(),
                       pages=0, chunk_count=0, size_bytes=len(content), status="processing",
                       embedding_model=active.embedding_model, embedding_dimensions=active.embedding_dimensions,
                       embedding_endpoint_hash=active.embedding_endpoint_hash()).model_dump()
        submission = asyncio.create_task(self._enqueue(job, content, replace_id))
        try:
            await asyncio.shield(submission)
        except asyncio.CancelledError:
            await submission
            raise
        return job

    async def _enqueue(self, job, content, replace_id):
        document_id = job["id"]
        async with self.lock:
            if self.worker is None or self.worker.done():
                raise ValueError("文档入库任务未运行，请检查服务状态")
            if self.queue.full():
                raise ValueError("文档入库队列已满，请稍后重试")
            path = self.directory / f"{document_id}.upload"
            try:
                await run_in_thread(atomic_bytes, path, content)
                await self._save({**self.jobs, document_id: job})
            except Exception:
                await run_in_thread(path.unlink, missing_ok=True)
                raise
            self.queue.put_nowait((document_id, replace_id))

    async def dismiss(self, document_id):
        async with self.lock:
            if document_id not in self.jobs:
                return False
            if self.jobs[document_id]["status"] != "failed":
                raise ValueError("请等待文档入库完成")
            await self._save({key: row for key, row in self.jobs.items() if key != document_id})
            return True

    async def _publish(self, store, document, chunks, vectors, content, previous):
        if previous is None and isinstance(store, LocalStore):
            await store.add_document(document, chunks, vectors, content)
            return
        async with self.state.embedding_manager.access.write():
            await store.add_document(document, chunks, vectors, content)
            if previous:
                try:
                    await store.retire_document(previous)
                except Exception:
                    await store.delete_document(document.id)
                    raise

    async def _process(self, job, path, replace_id):
        content = await run_in_thread(path.read_bytes)
        async with self.state.embedding_manager.mutation_lock:
            store = self.state.store
            active = self.state.models.settings
            named = await store.find_by_filename(job["filename"])
            previous = named
            if replace_id:
                previous = await store.get_document(replace_id)
                if not previous:
                    raise ValueError("要覆盖的文档已不存在")
                if named and named.id != replace_id:
                    raise ValueError("上传文件名已被其他文档使用")
            document, chunks = await run_in_thread(parse_document, job["filename"], content, active, job["id"])
            vectors = await self.state.models.embed_documents([chunk.text for chunk in chunks])
            task = asyncio.create_task(self._publish(store, document, chunks, vectors, content, previous))
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    async def _work(self):
        while True:
            document_id, replace_id = await self.queue.get()
            job = self.jobs[document_id]
            path = self.directory / f"{document_id}.upload"
            error = None
            try:
                await self._process(job, path, replace_id)
            except asyncio.CancelledError:
                if not await self.state.store.get_document(document_id):
                    error = "服务在入库完成前停止，请重新上传"
                raise
            except Exception as exc:
                logger.exception("文档入库失败：%s", document_id)
                error = str(exc) if isinstance(exc, ValueError) else "无法完成文档入库，请检查解析或模型服务日志"
            finally:
                await run_in_thread(path.unlink, missing_ok=True)
                try:
                    async with self.lock:
                        jobs = {key: row for key, row in self.jobs.items() if key != document_id}
                        if error:
                            jobs[document_id] = {**job, "status": "failed", "error": error}
                            failed = [key for key, row in jobs.items() if row["status"] == "failed"]
                            for key in failed[:-100]:
                                jobs.pop(key)
                        await self._save(jobs)
                finally:
                    self.queue.task_done()

    async def close(self):
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
