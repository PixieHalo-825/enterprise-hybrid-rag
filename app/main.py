import asyncio
import hmac
import json
import logging
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError

from app import SERVICE_ID
from app.config import get_settings
from app.conversation import ConversationService
from app.domain import SESSION_ID_PATTERN, ChatRequest, EvaluationRequest, SearchRequest
from app.embedding_manager import EmbeddingManager, create_store
from app.embedding_registry import EmbeddingProfileInput, EmbeddingRegistry
from app.evaluation import EvaluationService, demo_documents
from app.memory import EnterpriseMemory, LocalMemory
from app.model_registry import ModelProfileInput
from app.model_services import ModelServices
from app.parsing import parse_document
from app.retrieval import Retriever
from app.stores.local import run_in_thread

logger = logging.getLogger("knowledge")
settings = get_settings()


@asynccontextmanager
async def lifespan(application: FastAPI):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    embedding_registry = EmbeddingRegistry(settings)
    active_settings = embedding_registry.get().apply(settings)
    store = create_store(active_settings, embedding_registry.state.index_generation, require_existing=True)
    await store.initialize()
    await run_in_thread(embedding_registry.initialize)
    if settings.app_mode == "local":
        memory = LocalMemory(settings)
    else:
        memory = EnterpriseMemory(settings, store.es)
        await memory.initialize()
    models = ModelServices(active_settings)
    retriever = Retriever(active_settings, store, models)
    evaluation = EvaluationService(settings, store, retriever, models)
    application.state.store = store
    application.state.memory = memory
    application.state.models = models
    application.state.retriever = retriever
    application.state.evaluation = evaluation
    application.state.conversation = ConversationService(active_settings, store, memory, retriever, models)
    application.state.embedding_manager = EmbeddingManager(active_settings, embedding_registry, application)
    try:
        yield
    finally:
        await evaluation.close()
        await application.state.embedding_manager.close()
        await memory.close()
        await application.state.store.close()
        await models.close()


app = FastAPI(title="企业知识库", lifespan=lifespan)


@app.middleware("http")
async def authenticate(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path != "/api/health" and settings.app_access_key:
        supplied = request.headers.get("X-Access-Key", "")
        if not hmac.compare_digest(supplied.encode("utf-8"), settings.app_access_key.encode("utf-8")):
            return JSONResponse(status_code=401, content={"detail": "访问密钥无效或尚未填写"})
    return await call_next(request)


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


@app.get("/api/embedding-models/switch/status")
async def embedding_switch_status(request: Request):
    return request.app.state.embedding_manager.status


@app.get("/api/documents")
async def documents(request: Request, query: str = Query(default="", max_length=100),
                    cursor: str | None = Query(default=None, max_length=1000), limit: int = Query(default=50, ge=1, le=100)):
    async with request.app.state.embedding_manager.access.read():
        result, next_cursor = await request.app.state.store.list_documents(limit=limit, query=query, cursor=cursor)
    return {"items": [item.model_dump() for item in result], "next_cursor": next_cursor, "limit": limit}


@app.post("/api/documents")
async def upload_document(request: Request, file: Annotated[UploadFile, File()]):
    if not file.filename:
        raise ValueError("请选择文档")
    content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    manager = request.app.state.embedding_manager
    async with manager.mutation_lock, manager.access.read():
        active_settings = request.app.state.models.settings
        document, chunks = await asyncio.to_thread(parse_document, file.filename, content, active_settings)
        if await request.app.state.store.get_document(document.id):
            raise ValueError("该文档已在知识库中")
        vectors = await request.app.state.models.embed_documents([chunk.text for chunk in chunks])
        await request.app.state.store.add_document(document, chunks, vectors, content)
    return document.model_dump()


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
async def download_document(request: Request, document_id: str):
    if not document_id.startswith(("doc-", "demo-")) or not document_id.replace("-", "").isalnum():
        raise ValueError("文档编号无效")
    async with request.app.state.embedding_manager.access.read():
        document = await request.app.state.store.get_document(document_id)
        if not document:
            raise KeyError(document_id)
        path = await request.app.state.store.original_path(document_id)
    return FileResponse(path, filename=document.filename)


@app.delete("/api/documents/{document_id}")
async def delete_document(request: Request, document_id: str):
    if not document_id.startswith(("doc-", "demo-")) or not document_id.replace("-", "").isalnum():
        raise ValueError("文档编号无效")
    manager = request.app.state.embedding_manager
    async with manager.mutation_lock, manager.access.read():
        await request.app.state.store.delete_document(document_id)
    return {"deleted": document_id}


@app.post("/api/search")
async def search(request: Request, body: SearchRequest):
    async with request.app.state.embedding_manager.access.read():
        hits = await request.app.state.retriever.search(body.query, body.strategy, body.rerank, body.top_k)
    return {"items": [hit.as_dict() for hit in hits]}


@app.post("/api/chat")
async def chat(request: Request, body: ChatRequest):
    async with request.app.state.embedding_manager.access.read():
        return await request.app.state.conversation.ask(body.session_id, body.question, body.model_id)


@app.post("/api/chat/stream")
async def chat_stream(request: Request, body: ChatRequest):
    def encode(event, payload):
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def events():
        try:
            async with request.app.state.embedding_manager.access.read():
                stream = request.app.state.conversation.ask_stream(body.session_id, body.question, body.model_id)
                async with aclosing(stream):
                    async for event, payload in stream:
                        yield encode(event, payload)
        except ValueError as exc:
            yield encode("error", {"detail": str(exc)})
        except KeyError:
            yield encode("error", {"detail": "指定的对话模型不存在"})
        except (httpx.HTTPError, APIError) as exc:
            logger.warning("流式问答的模型服务调用失败：%s", type(exc).__name__)
            yield encode("error", {"detail": "模型服务连接或响应异常，请检查模型配置"})
        except Exception:
            logger.exception("流式问答失败")
            yield encode("error", {"detail": "问答处理失败，请查看服务日志"})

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
    return request.app.state.evaluation.import_business(await file.read(10 * 1024 * 1024 + 1))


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

