import asyncio
import hashlib
import json
import logging
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from app.domain import EvaluationRequest, GoldenCase
from app.stores.local import atomic_json, run_in_thread

logger = logging.getLogger("knowledge")


SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_data"
SAMPLE_FILES = {"demo": "demo.json", "hard": "benchmark_hard.json"}


def demo_documents(dataset="demo"):
    return json.loads((SAMPLE_PATH / SAMPLE_FILES[dataset]).read_text(encoding="utf-8"))


def demo_cases(dataset="demo"):
    cases = []
    for document in demo_documents(dataset):
        for index, question in enumerate(document["questions"], start=1):
            cases.append(GoldenCase(
                id=f"{document['id']}-{index:02d}", question=question,
                relevant_document_ids=[document["id"]], source="synthetic",
            ))
    return cases


class EvaluationService:
    def __init__(self, settings, store, retriever, models):
        self.settings = settings
        self.store = store
        self.retriever = retriever
        self.models = models
        self.root = settings.data_dir / "evaluations"
        self.root.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.business_path = self.root / "business.jsonl"
        self.running: dict[str, dict] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.start_lock = asyncio.Lock()

    def cases(self, dataset: str):
        if dataset in SAMPLE_FILES:
            return demo_cases(dataset)
        if not self.business_path.exists():
            return []
        return [GoldenCase.model_validate_json(line) for line in self.business_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def datasets(self):
        business = self.cases("business")
        return [
            {"id": "demo", "name": "模拟业务数据", "count": len(demo_cases()), "source": "synthetic"},
            {"id": "hard", "name": "挑战评估集", "count": len(demo_cases("hard")), "source": "synthetic"},
            {"id": "business", "name": "真实业务数据", "count": len(business), "source": "business"},
        ]

    def import_business(self, content: bytes):
        if len(content) > 10 * 1024 * 1024:
            raise ValueError("评估集不能超过 10 MB")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("评估集必须使用 UTF-8 编码") from exc
        cases = []
        ids = set()
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                case = GoldenCase.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"评估集第 {number} 行格式有误：{exc}") from exc
            if case.source != "business":
                raise ValueError(f"评估集第 {number} 行的 source 必须为 business")
            if case.id in ids:
                raise ValueError(f"评估集存在重复问题编号：{case.id}")
            ids.add(case.id)
            cases.append(case)
        if not cases:
            raise ValueError("评估集不能为空")
        if len(cases) > 10000:
            raise ValueError("单个评估集最多包含 10000 个问题")
        temporary = self.business_path.with_name(f".business.{uuid4().hex}.tmp")
        temporary.write_text("\n".join(case.model_dump_json() for case in cases) + "\n", encoding="utf-8")
        os.replace(temporary, self.business_path)
        return {"count": len(cases)}

    async def start(self, request: EvaluationRequest):
        async with self.start_lock:
            if any(item["status"] in {"queued", "running"} for item in self.running.values()):
                raise ValueError("已有评估任务正在运行")
            cases = await run_in_thread(self.cases, request.dataset)
            if not cases:
                raise ValueError("该评估集没有问题，请先导入")
            ids = {document_id for case in cases for document_id in case.relevant_document_ids}
            if request.dataset == "hard":
                samples = await run_in_thread(demo_documents, "hard")
                ids.update(item["id"] for item in samples)
            ordered = sorted(ids)
            missing = []
            for start in range(0, len(ordered), self.settings.evaluation_concurrency):
                batch = ordered[start:start + self.settings.evaluation_concurrency]
                documents = await asyncio.gather(*(self.store.get_document(document_id) for document_id in batch))
                missing.extend(document_id for document_id, document in zip(batch, documents, strict=True) if document is None)
                if len(missing) >= 10:
                    break
            if missing:
                raise ValueError(f"评估集引用的文档尚未入库：{', '.join(missing[:10])}")
            serialized = "\n".join(case.model_dump_json() for case in cases)
            run_id = uuid4().hex
            run = {
                "id": run_id, "status": "queued", "dataset": request.dataset,
                "dataset_hash": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
                "strategy": request.strategy, "rerank": request.rerank, "top_k": request.top_k,
                "total": len(cases), "completed": 0, "created_at": datetime.now(UTC).isoformat(),
            }
            self.running[run_id] = run
            self.tasks[run_id] = asyncio.create_task(self._run(run, cases))
            return dict(run)

    async def _evaluate_case(self, case, run, semaphore):
        async with semaphore:
            started = time.perf_counter()
            hits = await self.retriever.search(case.question, run["strategy"], run["rerank"], run["top_k"])
            latency = (time.perf_counter() - started) * 1000
            retrieved = [hit.chunk.document_id for hit in hits]
            relevant = set(case.relevant_document_ids)
            ranks = {}
            for rank, document_id in enumerate(retrieved, start=1):
                if document_id in relevant:
                    ranks.setdefault(document_id, rank)
            dcg = sum(1 / math.log2(rank + 1) for rank in ranks.values())
            ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), run["top_k"]) + 1))
            run["completed"] += 1
            return {
                "id": case.id, "question": case.question, "hit": bool(ranks),
                "recall": len(ranks) / len(relevant), "reciprocal_rank": 1 / min(ranks.values()) if ranks else 0,
                "ndcg": dcg / ideal, "latency_ms": round(latency, 2), "retrieved_document_ids": retrieved,
                "relevant_document_ids": case.relevant_document_ids,
            }

    async def _run(self, run, cases):
        run["status"] = "running"
        semaphore = asyncio.Semaphore(self.settings.evaluation_concurrency)
        tasks = [asyncio.create_task(self._evaluate_case(case, run, semaphore)) for case in cases]
        try:
            try:
                rows = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            count = len(rows)
            latencies = sorted(row["latency_ms"] for row in rows)
            run["metrics"] = {
                "hit_rate": sum(row["hit"] for row in rows) / count,
                "recall": sum(row["recall"] for row in rows) / count,
                "mrr": sum(row["reciprocal_rank"] for row in rows) / count,
                "ndcg": sum(row["ndcg"] for row in rows) / count,
                "avg_latency_ms": sum(latencies) / count,
                "p95_latency_ms": latencies[math.ceil(count * 0.95) - 1],
            }
            run["results"] = rows
            if self.models.settings.langfuse_enabled:
                client = self.models.langfuse()
                span = client.start_span(name="retrieval-evaluation", input={
                    "dataset": run["dataset"], "strategy": run["strategy"], "top_k": run["top_k"],
                }, metadata={"run_id": run["id"], "dataset_hash": run["dataset_hash"]})
                span.update(output=run["metrics"])
                for name, value in run["metrics"].items():
                    client.create_score(trace_id=span.trace_id, name=name, value=value)
                span.end()
                await asyncio.to_thread(client.flush)
            run["status"] = "completed"
        except asyncio.CancelledError:
            run["status"] = "cancelled"
            run["error"] = "服务停止，评估任务已取消"
            raise
        except Exception as exc:  # noqa: BLE001
            run["status"] = "failed"
            run["error"] = str(exc)
        finally:
            run["finished_at"] = datetime.now(UTC).isoformat()
            run_path = self.runs_dir / f"{run['id']}.json"
            saved = False
            try:
                await run_in_thread(atomic_json, run_path, run)
                saved = True
            except asyncio.CancelledError:
                saved = run_path.exists()
                raise
            except OSError:
                run["status"] = "failed"
                run["error"] = "评估结果保存失败，请检查存储目录"
                logger.exception("评估结果保存失败：%s", run["id"])
            finally:
                if saved:
                    self.running.pop(run["id"], None)
                self.tasks.pop(run["id"], None)

    def get_run(self, run_id: str):
        if run_id in self.running:
            return self.running[run_id]
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            raise KeyError(run_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def list_runs(self):
        runs = {}
        for path in self.runs_dir.glob("*.json"):
            item = json.loads(path.read_text(encoding="utf-8"))
            item.pop("results", None)
            runs[item["id"]] = item
        for run_id, run in self.running.items():
            runs[run_id] = {key: value for key, value in run.items() if key != "results"}
        return sorted(runs.values(), key=lambda item: item["created_at"], reverse=True)[:50]

    async def close(self):
        for task in self.tasks.values():
            task.cancel()
        if self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)

