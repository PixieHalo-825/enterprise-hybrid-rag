import threading

from app.config import Settings


class LocalEmbedding:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.device = None

    def _load(self):
        path = self.settings.embedding_model_path
        if not path.is_dir():
            raise ValueError(f"本地向量模型目录不存在：{path}")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ValueError("请先安装 requirements-local-reranker.txt 中的本地模型依赖") from exc
        device = self.settings.embedding_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("已选择 CUDA 向量模型，但当前 PyTorch 无法使用显卡")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
        self.torch = torch
        self.device = device

    def encode(self, texts: list[str]) -> list[list[float]]:
        with self.lock:
            if self.model is None:
                self._load()
            vectors = []
            batch_size = self.settings.embedding_batch_size
            for offset in range(0, len(texts), batch_size):
                inputs = self.tokenizer(
                    texts[offset:offset + batch_size], padding=True, truncation=True,
                    max_length=self.settings.embedding_max_length, return_tensors="pt",
                )
                inputs = {name: value.to(self.device) for name, value in inputs.items()}
                with self.torch.inference_mode():
                    hidden = self.model(**inputs, return_dict=True).last_hidden_state
                    if self.settings.embedding_pooling == "mean":
                        mask = inputs["attention_mask"].unsqueeze(-1)
                        embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                    else:
                        embedding = hidden[:, 0]
                    embedding = self.torch.nn.functional.normalize(embedding.float(), p=2, dim=1)
                vectors.extend(embedding.cpu().tolist())
            return vectors
