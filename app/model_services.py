import asyncio
import math
from contextlib import aclosing, nullcontext

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import tracing_context

from app.config import Settings
from app.domain import SearchHit
from app.model_registry import ModelProfile, ModelRegistry
from app.stores.local import run_in_thread


class GenerationInterrupted(ValueError):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def require_finished(reason: str | None, max_output_tokens: int):
    if reason == "stop":
        return
    if reason == "length":
        raise GenerationInterrupted("length", f"回答达到模型输出上限（当前设置为 {max_output_tokens} token），可在模型管理中调高上限或缩小问题范围")
    if reason == "content_filter":
        raise GenerationInterrupted("content_filter", "模型服务因内容过滤停止了回答")
    if not reason:
        raise GenerationInterrupted("missing_finish_reason", "模型连接提前结束，没有确认回答完成，请重试")
    raise GenerationInterrupted("unexpected_finish_reason", "模型服务未正常完成回答，请检查所选模型的接口配置")


class ModelServices:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._embeddings = None
        self._local_embedding = None
        self.registry = ModelRegistry(settings)
        self._chat_clients = {}
        self._langfuse = None
        self._local_reranker = None
        self._rerank_client = httpx.AsyncClient(timeout=60)

    def embeddings(self):
        if not self.settings.embedding_api_key:
            raise ValueError("请配置 EMBEDDING_API_KEY")
        if self._embeddings is None:
            self._embeddings = OpenAIEmbeddings(
                model=self.settings.embedding_model,
                base_url=self.settings.embedding_base_url,
                api_key=self.settings.embedding_api_key,
                dimensions=self.settings.embedding_dimensions,
                check_embedding_ctx_length=False,
                chunk_size=self.settings.embedding_batch_size,
                max_retries=0,
            )
        return self._embeddings

    def chat(self, profile: ModelProfile):
        if not profile.api_key:
            raise ValueError(f"请先在模型管理中配置“{profile.name}”的 API 密钥")
        signature = (profile.model, profile.base_url, profile.api_key, profile.max_output_tokens,
                     profile.model_dump_json(include={"extra_body"}))
        cached = self._chat_clients.get(profile.id)
        if cached is None or cached[0] != signature:
            client = ChatOpenAI(
                model=profile.model,
                base_url=profile.base_url,
                api_key=profile.api_key,
                temperature=0.1,
                max_tokens=profile.max_output_tokens,
                timeout=120,
                max_retries=0,
                stream_usage=True,
                extra_body=profile.extra_body,
            )
            self._chat_clients[profile.id] = (signature, client)
        return self._chat_clients[profile.id][1]

    def forget_chat(self, profile_id: str):
        self._chat_clients.pop(profile_id, None)

    def langfuse(self):
        if not self.settings.langfuse_enabled:
            return None
        if self._langfuse is None:
            from langfuse import Langfuse

            self._langfuse = Langfuse(
                public_key=self.settings.langfuse_public_key,
                secret_key=self.settings.langfuse_secret_key,
                host=self.settings.langfuse_host,
            )
        return self._langfuse

    def answer_trace(self, request_id: str, streaming: bool):
        client = self.langfuse()
        if client is None:
            return nullcontext()
        return client.start_as_current_observation(
            name="knowledge.chat", as_type="span",
            trace_context={"trace_id": client.create_trace_id(seed=request_id)},
            metadata={"request_id": request_id, "streaming": streaming},
        )

    def callbacks(self, session_id: str):
        if not self.settings.langfuse_enabled:
            return {}
        self.langfuse()
        from langfuse.langchain import CallbackHandler

        return {
            "callbacks": [CallbackHandler(public_key=self.settings.langfuse_public_key)],
            "metadata": {"langfuse_session_id": session_id},
        }

    def _check_vectors(self, vectors: list[list[float]], expected_count: int):
        if len(vectors) != expected_count:
            raise ValueError("向量服务返回的数量与输入不一致")
        for vector in vectors:
            if len(vector) != self.settings.embedding_dimensions:
                raise ValueError("向量维度与 EMBEDDING_DIMENSIONS 不一致")
            if not all(math.isfinite(value) for value in vector) or not any(vector):
                raise ValueError("向量服务返回了无效向量")
        return vectors

    async def embed_documents(self, texts: list[str]):
        if self.settings.embedding_backend == "local":
            if self._local_embedding is None:
                from app.local_embedding import LocalEmbedding

                self._local_embedding = LocalEmbedding(self.settings)
            vectors = await run_in_thread(self._local_embedding.encode, texts)
        else:
            with tracing_context(enabled=False):
                vectors = await self.embeddings().aembed_documents(texts)
        return self._check_vectors(vectors, len(texts))

    async def embed_query(self, query: str):
        instruction = self.settings.embedding_query_instruction.strip()
        text = f"{instruction}\n{query}" if instruction else query
        if self.settings.embedding_backend == "local":
            return (await self.embed_documents([text]))[0]
        with tracing_context(enabled=False):
            vector = await self.embeddings().aembed_query(text)
        return self._check_vectors([vector], 1)[0]

    async def rerank(self, query: str, hits: list[SearchHit], top_k: int):
        if not hits:
            return []
        if self.settings.rerank_backend == "local":
            if self._local_reranker is None:
                from app.local_reranker import LocalReranker

                self._local_reranker = LocalReranker(self.settings)
            scores = await run_in_thread(
                self._local_reranker.score, query, [hit.chunk.text for hit in hits],
            )
            results = [{"index": index, "score": score} for index, score in enumerate(scores)]
        else:
            headers = {}
            if self.settings.rerank_api_key:
                headers["Authorization"] = f"Bearer {self.settings.rerank_api_key}"
            response = await self._rerank_client.post(
                self.settings.rerank_url,
                headers=headers,
                json={"query": query, "texts": [hit.chunk.text for hit in hits], "truncate": True},
            )
            response.raise_for_status()
            results = response.json()
        if not isinstance(results, list) or len(results) != len(hits):
            raise ValueError("重排序服务返回了不完整的结果")
        ordered = []
        seen = set()
        for item in results:
            index = item["index"]
            score = float(item["score"])
            if not isinstance(index, int) or index < 0 or index >= len(hits) or index in seen or not math.isfinite(score):
                raise ValueError("重排序服务返回了无效的索引或分数")
            seen.add(index)
            hit = hits[index]
            hit.rerank_score = score
            ordered.append(hit)
        ordered.sort(key=lambda hit: hit.rerank_score, reverse=True)
        return ordered[:top_k]

    async def complete(self, system: str, human: str, session_id: str, profile: ModelProfile):
        with tracing_context(enabled=False):
            message = await self.chat(profile).ainvoke(
                [SystemMessage(content=system), HumanMessage(content=human)],
                config=self.callbacks(session_id),
            )
        require_finished(message.response_metadata.get("finish_reason"), profile.max_output_tokens)
        if not isinstance(message.content, str) or not message.content.strip():
            raise ValueError("模型没有返回有效文本")
        return message.content.strip(), message.usage_metadata or {}

    async def stream_complete(self, system: str, human: str, session_id: str, profile: ModelProfile):
        messages = [SystemMessage(content=system), HumanMessage(content=human)]
        finish_reason = None
        with tracing_context(enabled=False):
            stream = self.chat(profile).astream(messages, config=self.callbacks(session_id))
            async with aclosing(stream):
                async for chunk in stream:
                    if reason := chunk.response_metadata.get("finish_reason"):
                        finish_reason = reason
                    if chunk.text or chunk.usage_metadata:
                        yield chunk.text, chunk.usage_metadata
        require_finished(finish_reason, profile.max_output_tokens)

    async def close(self):
        await self._rerank_client.aclose()
        if self._langfuse is not None:
            await asyncio.to_thread(self._langfuse.flush)
            await asyncio.to_thread(self._langfuse.shutdown)

