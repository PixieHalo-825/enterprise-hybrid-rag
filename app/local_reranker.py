import threading

from app.config import Settings


class LocalReranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.torch = None
        self.tokenizer = None
        self.model = None

    def _load(self):
        path = self.settings.rerank_model_path
        if not path.is_dir():
            raise ValueError(f"本地重排模型不存在：{path}")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ValueError("请先安装 requirements-local-reranker.txt 中的本地重排依赖") from exc
        device = self.settings.rerank_device
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("已选择 CUDA 重排，但当前 PyTorch 无法使用显卡")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, dtype=dtype,
        )
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.torch = torch

    def score(self, query: str, texts: list[str]) -> list[float]:
        with self.lock:
            if self.model is None:
                self._load()
            scores = []
            for offset in range(0, len(texts), 4):
                batch = texts[offset:offset + 4]
                inputs = self.tokenizer(
                    [query] * len(batch), batch, padding=True, truncation=True,
                    max_length=self.settings.rerank_max_length, return_tensors="pt",
                )
                inputs = {name: value.to(self.settings.rerank_device) for name, value in inputs.items()}
                with self.torch.inference_mode():
                    logits = self.model(**inputs, return_dict=True).logits
                logits = logits.view(-1).float().cpu().double()
                bounds = self.torch.finfo(self.torch.float64)
                scores.extend(self.torch.sigmoid(logits).clamp(min=bounds.tiny, max=1.0 - bounds.eps).tolist())
            return scores
