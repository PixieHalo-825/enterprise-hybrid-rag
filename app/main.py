import asyncio
import hmac
import json
import logging
import re
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from elastic_transport import TransportError
from elasticsearch import ApiError as ElasticsearchError
from elasticsearch import AsyncElasticsearch
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from openai import APIConnectionError, APIError, APITimeoutError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app import SERVICE_ID
from app.config import get_settings
from app.conversation import ConversationService
from app.domain import SESSION_ID_PATTERN, ChatRequest, EvaluationRequest, SearchRequest
from app.embedding_manager import EmbeddingManager, create_store
from app.embedding_registry import EmbeddingProfileInput, EmbeddingRegistry
from app.evaluation import EvaluationService, demo_documents
from app.ingestion import Ingestion
from app.memory import EnterpriseMemory, LocalMemory
from app.model_registry import ModelProfileInput
from app.model_services import GenerationInterrupted, ModelServices
from app.parsing import parse_document
from app.retrieval import Retriever
from app.stores.local import run_in_thread

logger = logging.getLogger("uvicorn.error").getChild("knowledge")
settings = get_settings()


@asynccontextmanager
async def lifespan(application: FastAPI):
    await run_in_thread(settings.data_dir.mkdir, parents=True, exist_ok=True)
    owner = FileLock(settings.data_dir / ".index-owner.lock", timeout=0)
    try:
        owner.acquire()
    except Timeout as exc:
        raise RuntimeError("数据目录正在被另一个服务或索引重建命令使用") from exc
    application.state.startup_pending = True

    async def retry_enterprise_start():
        while True:
            try:
                async with serve(application):
                    await asyncio.Future()
            except (TransportError, RedisError):
                await asyncio.sleep(5)

    try:
        async with AsyncExitStack() as stack:
            try:
                await stack.enter_async_context(serve(application))
            except (TransportError, RedisError):
                logger.warning("Elasticsearch 或 Redis 尚不可用，服务将自动重试初始化")
                task = asyncio.create_task(retry_enterprise_start())
                try:
                    yield
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            else:
                yield
    finally:
        owner.release()


@asynccontextmanager
async def serve(application: FastAPI):
    async with AsyncExitStack() as cleanup:
        embedding_registry = await run_in_thread(EmbeddingRegistry, settings)
        active_settings = embedding_registry.get().apply(settings)
        store = await run_in_thread(create_store, active_settings, embedding_registry.state.index_generation, require_existing=True)

        async def close_store():
            await application.state.store.close()

        application.state.store = store
        cleanup.push_async_callback(close_store)
        await store.initialize()
        await run_in_thread(embedding_registry.initialize)
        memory = LocalMemory(settings) if settings.app_mode == "local" else EnterpriseMemory(settings, store.es)
        cleanup.push_async_callback(memory.close)
        if settings.app_mode == "enterprise":
            await memory.initialize()
        models = ModelServices(active_settings)
        cleanup.push_async_callback(models.close)
        retriever = Retriever(active_settings, store, models)
        evaluation = EvaluationService(settings, store, retriever, models)
        application.state.memory = memory
        application.state.models = models
        application.state.retriever = retriever
        application.state.evaluation = evaluation
        application.state.conversation = ConversationService(active_settings, store, memory, retriever, models)
        manager = EmbeddingManager(active_settings, embedding_registry, application)
        cleanup.push_async_callback(manager.close)
        cleanup.push_async_callback(evaluation.close)
        application.state.embedding_manager = manager
        ingestion = Ingestion(settings, application.state)
        cleanup.push_async_callback(ingestion.close)
        application.state.ingestion = ingestion
        await ingestion.start()
        application.state.startup_pending = False
        try:
            yield
        finally:
            application.state.startup_pending = True


app = FastAPI(title="企业知识库", lifespan=lifespan)


def log_event(level, event, **fields):
    logger.log(level, json.dumps({"event": event, **fields}, ensure_ascii=False))


@app.middleware("http")
async def authenticate(request: Request, call_next):
    supplied_id = request.headers.get("X-Request-ID", "")
    request_id = supplied_id if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", supplied_id) else uuid4().hex
    request.state.request_id = request_id
    started = perf_counter()
    path = request.url.path
    probe = path in {"/api/health", "/api/ready"}
    try:
        if path.startswith("/api/") and not probe and settings.app_access_key and not hmac.compare_digest(
            request.headers.get("X-Access-Key", "").encode("utf-8"), settings.app_access_key.encode("utf-8"),
        ):
            response = JSONResponse(status_code=401, content={"detail": "访问密钥无效或尚未填写"})
        elif path.startswith("/api/") and not probe and getattr(request.app.state, "startup_pending", False):
            response = JSONResponse(status_code=503, content={"detail": "知识库尚未就绪，请检查 /api/ready"})
        else:
            response = await call_next(request)
    except Exception:
        if not path.startswith("/api/"):
            raise
        logger.exception("API 请求失败：%s", request_id)
        response = JSONResponse(status_code=500, content={"detail": "服务内部错误"})
    response.headers["X-Request-ID"] = request_id
    if path.startswith("/api/") and not probe:
        route = request.scope.get("route")
        log_event(logging.INFO, "http.response", request_id=request_id, method=request.method,
                  route=route.path if route else path, status=response.status_code,
                  response_start_ms=round((perf_counter() - started) * 1000, 2))
    return response


@app.exception_handler(GenerationInterrupted)
async def generation_error_handler(request: Request, exc: GenerationInterrupted):
    return JSONResponse(status_code=502, content={"detail": str(exc), "reason": exc.reason})


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def key_error_handler(request: Request, exc: KeyError):
    return JSONResponse(status_code=404, content={"detail": "指定的记录不存在"})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    if request.url.path.startswith(("/api/models", "/api/embedding-models")):
        message = exc.errors()[0]["msg"] if exc.errors() else "请求格式错误"
        return JSONResponse(status_code=422, content={"detail": f"模型配置无效：{message}"})
    from fastapi.exception_handlers import request_validation_exception_handler

    return await request_validation_exception_handler(request, exc)


@app.exception_handler(httpx.HTTPError)
async def model_error_handler(request: Request, exc: httpx.HTTPError):
    logger.warning("模型服务调用失败：%s", exc)
    return JSONResponse(status_code=503, content={"detail": f"模型服务连接或响应异常：{exc}"})


@app.exception_handler(APIError)
async def openai_error_handler(request: Request, exc: APIError):
    logger.warning("模型服务调用失败：%s", exc)
    return JSONResponse(status_code=503, content={"detail": f"模型服务调用失败：{exc}"})


@app.get("/api/health")
async def health():
    return {"service": SERVICE_ID, "status": "ok", "auth_required": bool(settings.app_access_key)}


def data_writable():
    with TemporaryFile(dir=settings.data_dir) as probe:
        probe.write(b"ready")


def local_model_configured(path):
    return (path / "config.json").is_file() and find_spec("torch") is not None and find_spec("transformers") is not None


@app.get("/api/ready")
async def ready(request: Request):
    state = request.app.state
    initialized = not getattr(state, "startup_pending", True)
    checks = {"startup": {"ok": initialized, "detail": "服务初始化"}}
    if initialized:
        worker = state.ingestion.worker
        checks["ingestion"] = {"ok": worker is not None and not worker.done(), "detail": "文档入库任务运行中"}

    async def probe(name, operation, detail):
        try:
            async with asyncio.timeout(2):
                ok = await operation()
            checks[name] = {"ok": ok is not False, "detail": detail}
        except (TimeoutError, OSError, TransportError, RedisError, ElasticsearchError):
            checks[name] = {"ok": False, "detail": detail}

    async def elasticsearch():
        auth = (settings.elasticsearch_username, settings.elasticsearch_password) if settings.elasticsearch_username else None
        async with AsyncElasticsearch(settings.elasticsearch_url, basic_auth=auth, max_retries=0) as client:
            health = await client.cluster.health()
            return health["status"] in {"green", "yellow"}

    async def redis():
        async with Redis.from_url(settings.redis_url) as client:
            return await client.ping()

    async def configuration():
        if initialized:
            models = state.models
            default = models.registry.get()
            active = models.settings
        else:
            from app.model_registry import ModelRegistry

            active = (await run_in_thread(EmbeddingRegistry, settings)).get().apply(settings)
            default = (await run_in_thread(ModelRegistry, settings)).get()
        checks["chat"] = {"ok": bool(default.api_key), "detail": "默认对话模型凭据"}
        if active.embedding_backend == "local":
            embedding_ok = await run_in_thread(local_model_configured, active.embedding_model_path)
        else:
            embedding_ok = bool(active.embedding_api_key)
        checks["embedding"] = {"ok": embedding_ok, "detail": "向量模型凭据或本地模型文件及依赖"}
        if active.rerank_enabled:
            if active.rerank_backend == "local":
                rerank_ok = await run_in_thread(local_model_configured, active.rerank_model_path)
            else:
                url = httpx.URL(active.rerank_url)
                rerank_ok = url.scheme in {"http", "https"} and bool(url.host)
            checks["rerank"] = {"ok": rerank_ok, "detail": "重排服务地址或本地模型文件及依赖"}

    async def model_probe():
        try:
            await configuration()
        except (OSError, ValueError, httpx.InvalidURL):
            checks["model_configuration"] = {"ok": False, "detail": "无法读取或验证模型配置"}

    probes = [probe("data_dir", lambda: run_in_thread(data_writable), "数据目录可写"), model_probe()]
    if settings.app_mode == "enterprise":
        probes.extend((probe("elasticsearch", elasticsearch, "Elasticsearch 集群可用"),
                       probe("redis", redis, "Redis 可用")))
    await asyncio.gather(*probes)
    ok = all(check["ok"] for check in checks.values())
    return JSONResponse(status_code=200 if ok else 503,
                        content={"service": SERVICE_ID, "status": "ready" if ok else "unavailable", "checks": checks})


@app.get("/api/overview")
async def overview(request: Request):
    manager = request.app.state.embedding_manager
    async with manager.access.read():
        statistics = await request.app.state.store.stats()
        default_model = request.app.state.models.registry.get()
        return {
            "mode": settings.app_mode, **statistics,
            "models": {
                "chat": default_model.model, "chat_configured": bool(default_model.api_key),
                "embedding": request.app.state.models.settings.embedding_model,
                "embedding_configured": manager.configured(manager.registry.get()),
                "rerank_enabled": settings.rerank_enabled,
            },
            "langfuse_enabled": settings.langfuse_enabled,
        }


@app.get("/api/models")
async def list_models(request: Request):
    return request.app.state.models.registry.list()


@app.post("/api/models", status_code=201)
async def create_model(request: Request, body: ModelProfileInput):
    return request.app.state.models.registry.create(body)


@app.put("/api/models/{profile_id}")
async def update_model(request: Request, profile_id: str, body: ModelProfileInput):
    models = request.app.state.models
    profile = models.registry.update(profile_id, body)
    models.forget_chat(profile_id)
    return profile


@app.put("/api/models/{profile_id}/default")
async def default_model(request: Request, profile_id: str):
    return request.app.state.models.registry.set_default(profile_id)


@app.delete("/api/models/{profile_id}")
async def delete_model(request: Request, profile_id: str):
    models = request.app.state.models
    models.registry.delete(profile_id)
    models.forget_chat(profile_id)
    return {"deleted": profile_id}


@app.post("/api/models/{profile_id}/test")
async def test_model(request: Request, profile_id: str):
    models = request.app.state.models
    profile = models.registry.get(profile_id)
    await models.complete("你是连接测试助手，只需简短回答。", "请回复 OK。", f"model-check-{profile.id}", profile)
    return {"status": "ok", "id": profile.id, "model": profile.model}


@app.get("/api/embedding-models")
async def embedding_models(request: Request):
    manager = request.app.state.embedding_manager
    return {**manager.registry.list(), "switch": dict(manager.status)}


@app.post("/api/embedding-models", status_code=201)
async def create_embedding_model(request: Request, body: EmbeddingProfileInput):
    manager = request.app.state.embedding_manager
    async with manager.control_lock:
        manager.require_idle()
        return await run_in_thread(manager.registry.save, body)


@app.put("/api/embedding-models/{profile_id}")
async def update_embedding_model(request: Request, profile_id: str, body: EmbeddingProfileInput):
    manager = request.app.state.embedding_manager
    async with manager.control_lock:
        manager.require_idle()
        return await run_in_thread(manager.registry.save, body, profile_id)


@app.delete("/api/embedding-models/{profile_id}")
async def delete_embedding_model(request: Request, profile_id: str):
    manager = request.app.state.embedding_manager
    async with manager.control_lock:
        manager.require_idle()
        await run_in_thread(manager.registry.delete, profile_id)
    return {"deleted": profile_id}


@app.post("/api/embedding-models/{profile_id}/test")
async def test_embedding_model(request: Request, profile_id: str):
    return await request.app.state.embedding_manager.test(profile_id)


@app.post("/api/embedding-models/{profile_id}/activate", status_code=202)
async def activate_embedding_model(request: Request, profile_id: str):
    return await request.app.state.embedding_manager.start_switch(profile_id)


@app.post("/api/documents/reindex", status_code=202)
async def reindex_documents(request: Request):
    manager = request.app.state.embedding_manager
    return await manager.start_switch(manager.registry.state.active_id, from_originals=True)


@app.get("/api/embedding-models/switch/status")
async def embedding_switch_status(request: Request):
    return request.app.state.embedding_manager.status


@app.get("/api/documents")
async def documents(request: Request, query: str = Query(default="", max_length=100),
                    cursor: str | None = Query(default=None, max_length=1000), limit: int = Query(default=50, ge=1, le=100)):
    async with request.app.state.embedding_manager.access.read():
        result, next_cursor = await request.app.state.store.list_documents(limit=limit, query=query, cursor=cursor)
        ingestion = request.app.state.ingestion
        pending = ingestion.list(query)
        processing = any(job["status"] == "processing" for job in ingestion.jobs.values())
    ready_ids = {item.id for item in result}
    return {"items": [item.model_dump() for item in result], "next_cursor": next_cursor, "limit": limit,
            "ingestion": [job for job in pending if job["id"] not in ready_ids], "processing": processing}


DOCUMENT_ID_PATTERN = r"^(doc|demo)-[a-zA-Z0-9-]{1,80}$"


@app.post("/api/documents", status_code=202)
async def upload_document(request: Request, file: Annotated[UploadFile, File()],
                          replace_id: str | None = Query(default=None, pattern=DOCUMENT_ID_PATTERN)):
    if not file.filename:
        raise ValueError("请选择文档")
    content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    return await request.app.state.ingestion.submit(file.filename, content, replace_id)


@app.post("/api/demo/load")
async def load_demo(request: Request, dataset: Literal["demo", "hard"] = "demo"):
    manager = request.app.state.embedding_manager
    async with manager.mutation_lock, manager.access.read():
        return await _load_demo(request, dataset)


async def _load_demo(request: Request, dataset: str):
    active_settings = request.app.state.models.settings
    pending = []
    skipped = []
    for item in await run_in_thread(demo_documents, dataset):
        if await request.app.state.store.get_document(item["id"]):
            skipped.append(item["id"])
            continue
        content = item["content"].encode("utf-8")
        document, chunks = await asyncio.to_thread(parse_document, item["title"], content, active_settings, item["id"])
        pending.append((document, chunks, content))
    if pending:
        all_texts = [chunk.text for _, chunks, _ in pending for chunk in chunks]
        all_vectors = await request.app.state.models.embed_documents(all_texts)
        position = 0
        for document, chunks, content in pending:
            vectors = all_vectors[position:position + len(chunks)]
            await request.app.state.store.add_document(document, chunks, vectors, content)
            position += len(chunks)
    return {"added": len(pending), "skipped": len(skipped)}


@app.get("/api/documents/{document_id}/file")
async def download_document(request: Request, document_id: Annotated[str, PathParam(pattern=DOCUMENT_ID_PATTERN)]):
    async with request.app.state.embedding_manager.access.read():
        document = await request.app.state.store.get_document(document_id)
        if not document:
            raise KeyError(document_id)
        path = await request.app.state.store.original_path(document_id)
    return FileResponse(path, filename=document.filename)


@app.delete("/api/documents/{document_id}")
async def delete_document(request: Request, document_id: Annotated[str, PathParam(pattern=DOCUMENT_ID_PATTERN)]):
    if await request.app.state.ingestion.dismiss(document_id):
        return {"deleted": document_id}
    manager = request.app.state.embedding_manager
    async with manager.mutation_lock, manager.access.write():
        await request.app.state.store.delete_document(document_id)
    return {"deleted": document_id}


@app.post("/api/search")
async def search(request: Request, body: SearchRequest):
    async with request.app.state.embedding_manager.access.read():
        hits = await request.app.state.retriever.search(body.query, body.strategy, body.rerank, body.top_k)
    return {"items": [hit.as_dict() for hit in hits]}


@asynccontextmanager
async def trace_answer(request, streaming):
    request_id = request.state.request_id
    started = perf_counter()
    metadata = {"request_id": request_id, "streaming": streaming, "status": "error"}
    with request.app.state.models.answer_trace(request_id, streaming) as span:
        def finish(result):
            result["request_id"] = request_id
            metadata.update(status="ok", **result["timings_ms"])
            return result

        try:
            yield finish
        except (asyncio.CancelledError, GeneratorExit):
            if metadata["status"] != "ok":
                metadata["status"] = "cancelled"
            raise
        except GenerationInterrupted as exc:
            metadata["reason"] = exc.reason
            raise
        except (APITimeoutError, httpx.TimeoutException, TimeoutError):
            metadata["reason"] = "timeout"
            raise
        except (APIConnectionError, httpx.TransportError):
            metadata["reason"] = "connection"
            raise
        finally:
            metadata.setdefault("total_ms", round((perf_counter() - started) * 1000, 2))
            if span:
                span.update(metadata=metadata)
            log_event(logging.INFO, "chat.completed", **metadata)


@app.post("/api/chat")
async def chat(request: Request, body: ChatRequest):
    async with trace_answer(request, False) as finish, request.app.state.embedding_manager.access.read():
        result = await request.app.state.conversation.ask(body.session_id, body.question, body.model_id)
        return finish(result)


@app.post("/api/chat/stream")
async def chat_stream(request: Request, body: ChatRequest):
    def encode(event, payload):
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def events():
        try:
            async with trace_answer(request, True) as finish, request.app.state.embedding_manager.access.read():
                stream = request.app.state.conversation.ask_stream(body.session_id, body.question, body.model_id)
                async with aclosing(stream):
                    async for event, payload in stream:
                        yield encode(event, finish(payload) if event == "done" else payload)
        except (APITimeoutError, httpx.TimeoutException, TimeoutError):
            yield encode("error", {"detail": "模型响应超时，回答未完成，请重试", "request_id": request.state.request_id})
        except (APIConnectionError, httpx.TransportError):
            yield encode("error", {"detail": "与模型服务的连接中断，回答未完成，请重试", "request_id": request.state.request_id})
        except (ValueError, KeyError, httpx.HTTPError, APIError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "模型或知识库暂不可用，请检查服务配置"
            yield encode("error", {"detail": message, "request_id": request.state.request_id})
        except Exception:
            logger.exception("流式问答失败：%s", request.state.request_id)
            yield encode("error", {"detail": "流式问答失败，请稍后重试", "request_id": request.state.request_id})

    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no",
    })


SessionId = Annotated[str, PathParam(pattern=SESSION_ID_PATTERN)]


@app.get("/api/sessions")
async def list_sessions(request: Request):
    async with request.app.state.embedding_manager.access.read():
        return {"items": await request.app.state.memory.list_sessions()}


@app.get("/api/sessions/{session_id}")
async def session_history(request: Request, session_id: SessionId):
    async with request.app.state.embedding_manager.access.read():
        return {"turns": await request.app.state.memory.history(session_id)}


@app.delete("/api/sessions/{session_id}")
async def delete_session(request: Request, session_id: SessionId):
    async with request.app.state.embedding_manager.access.read():
        await request.app.state.conversation.delete_session(session_id)
    return {"deleted": session_id}


@app.get("/api/evaluations/datasets")
async def datasets(request: Request):
    return {"items": await run_in_thread(request.app.state.evaluation.datasets)}


@app.get("/api/evaluations/datasets/{dataset}")
async def dataset_contents(request: Request, dataset: str):
    if dataset not in {"demo", "hard", "business"}:
        raise ValueError("评估集不存在")
    cases = await run_in_thread(request.app.state.evaluation.cases, dataset)
    return {"items": [case.model_dump() for case in cases]}


@app.post("/api/evaluations/datasets/business")
async def import_dataset(request: Request, file: Annotated[UploadFile, File()]):
    content = await file.read(10 * 1024 * 1024 + 1)
    return await run_in_thread(request.app.state.evaluation.import_business, content)


@app.post("/api/evaluations/runs")
async def start_evaluation(request: Request, body: EvaluationRequest):
    manager = request.app.state.embedding_manager
    async with manager.control_lock:
        manager.require_idle()
        async with manager.access.read():
            return await request.app.state.evaluation.start(body)


@app.get("/api/evaluations/runs")
async def evaluation_runs(request: Request):
    return {"items": request.app.state.evaluation.list_runs()}


@app.get("/api/evaluations/runs/{run_id}")
async def evaluation_run(request: Request, run_id: str):
    if len(run_id) != 32 or not all(char in "0123456789abcdef" for char in run_id):
        raise ValueError("评估任务编号无效")
    return request.app.state.evaluation.get_run(run_id)


frontend = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")

