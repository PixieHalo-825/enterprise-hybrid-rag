# 知衡 · 企业级混合检索知识库

一个面向金融和垂直领域资料的 RAG 知识库项目，支持文档入库、混合检索、带来源的问答、模型切换和检索效果评估。

项目提供 Windows 启动器、本地轻量模式和 Elasticsearch + Redis 模式。仓库内的保险条款、研报和评估问题均为虚构演示数据。

## 功能

- **文档入库**：后台解析 PDF、Word、Excel、TXT 和 Markdown，按页分块并生成向量。页面显示任务状态，问答结果可查看原文片段和页码。
- **混合检索**：并行执行 BM25 关键词检索和向量检索，使用加权 RRF 融合排名，可选 BGE 重排序。
- **对话记忆**：结合最近对话和相关历史，支持追问改写与上下文长度控制。
- **模型管理**：通过页面管理 OpenAI 兼容对话模型，以及本地或 OpenAI 兼容的向量模型；切换向量模型时重建索引。
- **检索评估**：内置 12 份模拟文档和 60 个问题，支持导入业务评估集，比较 Hit Rate、Recall、MRR 和 P95 检索耗时。
- **可观测性**：可选择接入 Langfuse，记录模型调用和评估结果。

## 最近更新（2026-12-02 · v0.4）

- 文档上传先返回受理状态，知识库页面自动刷新。上传同名文件会覆盖原文档，也可以在列表中选中“覆盖”并指定新文件。新版本入库失败时，旧版本仍可检索。
- 模型管理增加“按原件重建”，可以用当前模型重新解析和分块；修改 `.env` 中的向量模型配置后，也可以停服执行重建命令。
- 普通与流式问答返回请求 ID 和分阶段耗时，便于和结构化日志、Langfuse 记录关联。
- 新增应用容器、就绪探针和 GitHub Actions 验证流程。
- 修复问答生成中途截断：默认输出上限提高到 4096 token，可按模型配置；达到上限或连接中断时保留已生成的文字，并提示回答未完成。未完成的回答不写入会话历史。

### 2026-12-01 · v0.3

- 问答支持流式输出、阶段提示和停止生成；完整回答保存到历史会话，支持切换和删除。Markdown 回答中的引用可以定位到来源卡片。
- 新增 Word、Excel 和 PDF 表格解析，PDF 引用保留跨页范围。纯扫描页仍需先做 OCR。
- 升级中文关键词检索，增加相似度门槛和单文档片段上限。已有本地向量继续复用。
- 内置 12 份虚构挑战资料和 40 道题，支持并发评估及 Recall、MRR、NDCG@K、平均耗时对比。在「知识库」载入挑战资料后，到「检索评估」选择挑战评估集。

已有安装请先执行 `.venv\Scripts\python.exe -m pip install -r requirements.txt`，再重启服务。

### 2026-11-30

- 新增本地 BGE-M3 向量模型，以及向量模型的添加、测试、切换和重建进度界面；也可配置 OpenAI 兼容向量接口。
- 切换向量模型时，系统在独立索引中重新生成文档向量，完成后启用新索引，保留原文档与旧索引。
- 改进 PDF 部分扫描页处理、文档入库回滚、异步检索和企业模式对话历史读取，并优化会话与评估任务资源管理。
- 改进本地重排序长度配置、模型连接复用、前端模型管理和启动器，新增自动化回归测试。

模型权重、业务文档、密钥和本地索引不包含在仓库中；新环境请按下文安装依赖、下载模型并配置需要的服务。

## 工作流程

```text
文档 → 解析与分块 → 向量化 → 本地文件索引 / Elasticsearch
问题 + 最近对话 → 追问改写 → BM25 + 向量召回 → 加权 RRF → 可选重排
检索片段 + 相关历史 → 模型生成回答及来源
```

本地模式将文档、哈希索引和向量保存在文件中，并使用内存中的索引检索，无需部署独立向量数据库。企业模式使用 Elasticsearch 存储文档索引和向量，Redis 保存近期对话，Elasticsearch 检索历史对话。两种模式都可使用本地向量模型。

## 快速开始

### 1. 准备环境

需要 Windows、Python 3.11 或更高版本（包含 tkinter）。生成问答需要可用的 OpenAI 兼容对话接口；本地向量模型在下载后无需向量服务。安装依赖和下载模型需要网络访问。克隆私有仓库前，请使用有权限的 GitHub 账号完成身份验证。

在 PowerShell 中执行：

```powershell
git clone https://github.com/PixieHalo-825/enterprise-hybrid-rag.git
cd enterprise-hybrid-rag
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

如果已经有项目目录或 `.env`，请跳过相应的克隆或复制步骤。

### 2. 配置模型

在 `.env` 中填写对话模型接口，并配置本地向量模型。以下是使用通义千问对话接口与本地 BGE-M3 的示例：

```dotenv
APP_MODE=local

QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen3-32b
QWEN_API_KEY=替换为对话模型密钥
QWEN_EXTRA_BODY={"enable_thinking":false}

EMBEDDING_BACKEND=local
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_MODEL_PATH=./data/models/bge-m3
EMBEDDING_DIMENSIONS=1024
EMBEDDING_DEVICE=auto
EMBEDDING_BATCH_SIZE=4

RERANK_ENABLED=false
```

完整配置见 [`.env.example`](.env.example)。首次体验若没有启动重排服务，请将 `RERANK_ENABLED` 设为 `false`；接入重排服务后可重新启用。

安装本地模型依赖并下载 BGE-M3（约 2.3 GB）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-local-reranker.txt
@'
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download("BAAI/bge-m3", local_dir="data/models/bge-m3", allow_patterns=[
    "config.json", "pytorch_model.bin", "sentencepiece.bpe.model",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
])
'@ | .\.venv\Scripts\python.exe -
```

本地向量模型和重排模型是两个独立模型。BGE-M3 用于生成向量，`bge-reranker-v2-m3` 用于重排序。也可以在“模型管理”添加 OpenAI 兼容的向量接口，维度必须与模型实际输出一致。其他对话模型服务商可能不接受 `enable_thinking`，请按其接口要求调整 `QWEN_EXTRA_BODY`。

`QWEN_*` 和 `EMBEDDING_*` 用于初始化模型配置。通过“模型管理”保存或切换后，请在页面继续管理对应模型。

### 3. 启动并使用

双击项目根目录的 [`启动知识库.bat`](启动知识库.bat)。启动器会启动服务并打开浏览器，地址为 `http://127.0.0.1:8000`；关闭启动器会停止由它启动的服务。

也可在项目根目录直接启动：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

1. 打开“知识库”，点击“载入演示资料”，或上传 PDF、TXT、Markdown 文档。
2. 打开“智能问答”，选择对话模型并提问，例如“雇主责任险主要保障什么责任？”。
3. 在“模型管理”中添加、测试和切换对话模型或向量模型。
4. 在“检索评估”中选择演示数据、检索策略和 Top K，运行评估并比较结果。

文本文件需使用 UTF-8 编码；纯扫描版 PDF 需先进行 OCR，混合文档中的纯图片扫描页会跳过并提示页码；带密码的 PDF 需先解除密码。默认单文件大小上限为 25 MB。选择本地向量模型时，文档向量化不调用云端向量服务；对话模型或其他接口的费用以服务商计费为准。

## 部署模式

### 本地模式

`APP_MODE=local` 为默认模式。文档、向量、对话历史和评估数据存放在 `DATA_DIR`（默认 `./data`）中，适合本地体验和中小规模资料库。

### Elasticsearch + Redis 模式

安装 Docker Desktop 后，在项目根目录启动依赖：

```powershell
docker compose up -d elasticsearch redis
```

在 `.env` 中设置：

```dotenv
APP_MODE=enterprise
APP_ACCESS_KEY=替换为访问密钥
ELASTICSEARCH_URL=http://127.0.0.1:9200
REDIS_URL=redis://127.0.0.1:6379/0
```

随后重启知识库服务，并在页面输入 `APP_ACCESS_KEY`。若 Elasticsearch 启用了认证，还需设置 `ELASTICSEARCH_USERNAME` 和 `ELASTICSEARCH_PASSWORD`。

企业模式下，原始文件仍保存在本地 `DATA_DIR/enterprise/originals`，备份时需要同时保存数据目录和 Elasticsearch、Redis 数据。

### 使用 Docker Compose 启动全栈

在 `.env` 设置 `APP_MODE=enterprise`、`APP_ACCESS_KEY` 和可用的模型配置，再运行 `docker compose up -d --build --wait`。应用监听 `http://127.0.0.1:8000`，使用独立的 Docker 数据卷。`GET /api/health` 检查应用是否存活；`GET /api/ready` 检查应用初始化、数据目录、模型配置以及企业模式的 Elasticsearch / Redis，任一检查失败时返回 `503` 和明细。模型检查验证配置和本地文件；调用外部模型可在「模型管理」中单独测试。

如果要复用 Windows 已下载的本地模型，在 `.env` 设置 `INSTALL_LOCAL_MODELS=true` 和 `KNOWLEDGE_MODELS_VOLUME=./data/models`，把模型路径写成容器内相对路径（例如 `EMBEDDING_MODEL_PATH=./data/models/bge-m3`），设备使用 `cpu`。模型权重不会随镜像构建下载。使用 TEI 重排时，设置 `RERANK_BACKEND=tei`、`RERANK_ENABLED=true`，再用 `docker compose --profile models up -d --build --wait` 启动。

### 从原件重建索引

只调整分块或希望按当前模型重建时，在「模型管理」点“按原件重建”。重建期间继续读取旧索引，完成后切换新索引。

如果修改了 `.env` 中的 `EMBEDDING_MODEL`、`EMBEDDING_DIMENSIONS` 或其他向量设置，先停止知识库服务（企业模式的 Elasticsearch、Redis 保持运行），在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -m scripts.reindex
```

命令默认使用 `.env` 中的向量设置；加 `--active-profile` 可沿用页面当前启用的配置。该命令保留文档 ID。覆盖上传则生成新文档 ID；业务评估集引用了旧 ID 时，需要更新对应的 `relevant_document_ids`。

### 启用重排序

Compose 提供基于 Hugging Face TEI 的 `BAAI/bge-reranker-v2-m3` CPU 服务：

```powershell
docker compose --profile models up -d reranker
```

首次启动需要下载模型。在 `.env` 中设置 `RERANK_ENABLED=true` 和 `RERANK_BACKEND=tei`，默认重排地址为 `http://127.0.0.1:8081/rerank`，然后重启知识库服务。也可通过 `RERANK_URL` 和 `RERANK_API_KEY` 配置其他兼容 TEI 的重排服务。

### Windows 本地重排序

不使用 Docker 时，可以直接在本机加载 BGE 模型。使用支持 CUDA 12.8 的 NVIDIA 显卡时，可先安装对应的 PyTorch：

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
```

然后安装依赖并下载模型（约 2.3 GB）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-local-reranker.txt
@'
from modelscope.hub.snapshot_download import snapshot_download

snapshot_download(
    "BAAI/bge-reranker-v2-m3",
    local_dir="data/models/bge-reranker-v2-m3",
    allow_patterns=[
        "config.json", "model.safetensors", "sentencepiece.bpe.model",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
    ],
)
'@ | .\.venv\Scripts\python.exe -
```

在 `.env` 中设置 `RERANK_ENABLED=true` 和 `RERANK_BACKEND=local`。模型目录由 `RERANK_MODEL_PATH` 指定，默认使用 `data/models/bge-reranker-v2-m3`；`RERANK_DEVICE=cpu` 使用 CPU，设置为 `cuda` 时需安装支持本机 NVIDIA 驱动的 PyTorch CUDA 版本。修改后重启服务。首次重排时会加载模型。

## 配置参考

| 配置 | 作用 |
| --- | --- |
| `DATA_DIR` | 本地数据目录，默认为 `./data` |
| `APP_ACCESS_KEY` | API 共享访问密钥，企业模式必填 |
| `QWEN_BASE_URL`、`QWEN_MODEL`、`QWEN_API_KEY` | 默认对话模型的初始配置 |
| `EMBEDDING_BACKEND`、`EMBEDDING_MODEL` | 初始向量模型类型和模型 ID |
| `EMBEDDING_MODEL_PATH`、`EMBEDDING_DEVICE`、`EMBEDDING_POOLING` | 本地模型目录、运行设备和池化方式 |
| `EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY` | OpenAI 兼容向量接口地址和密钥 |
| `EMBEDDING_DIMENSIONS`、`EMBEDDING_BATCH_SIZE` | 向量维度和请求批量大小 |
| `RERANK_ENABLED`、`RERANK_BACKEND` | 重排序开关和后端（`tei` 或 `local`） |
| `RERANK_URL`、`RERANK_API_KEY` | TEI 重排序接口配置 |
| `RERANK_MODEL_PATH`、`RERANK_DEVICE`、`RERANK_MAX_LENGTH` | 本地 BGE 模型路径、运行设备和最大输入长度 |
| `KEYWORD_WEIGHT` | 混合检索中关键词排名的权重，默认 `0.55`；向量权重为 `1 - KEYWORD_WEIGHT` |
| `LANGFUSE_ENABLED`、`LANGFUSE_HOST`、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY` | 可选的 Langfuse 跟踪和评估记录 |

混合检索对关键词和向量结果分别计算排名，并按 `关键词权重 / (RRF 常数 + 关键词排名) + 向量权重 / (RRF 常数 + 向量排名)` 融合。`CANDIDATE_COUNT`、`RRF_CONSTANT`、`RESULT_COUNT` 等参数也可通过环境变量调整。

在模型管理页面切换向量模型时，系统根据已存储的文档片段重建一份新索引，成功后启用；切换期间仍可检索，文档增删会等待完成，原文件和旧索引会保留。重建需要足够的磁盘和模型运行资源。

## 业务评估

在“检索评估”中导入 UTF-8 编码的 JSONL 文件，每行一个问题：

```jsonl
{"id":"q-001","question":"雇主责任险主要保障什么责任？","relevant_document_ids":["doc-替换为知识库中的文档编号"],"source":"business"}
```

每个问题的 `id` 必须唯一，`source` 必须为 `business`。先上传相关文档，再从知识库列表复制实际文档编号；评估前系统会检查标注文档是否已入库。导入会替换之前的业务评估集，文件上限为 10 MB，最多 10,000 个问题。

- **Hit Rate**：至少命中一份相关文档的问题占比。
- **Recall**：每个问题命中的相关文档数占其标注相关文档总数的比例，再对问题取平均。
- **MRR**：首个相关文档在返回片段中的排名倒数，再对问题取平均。
- **P95 耗时**：各问题检索及所选重排耗时的第 95 百分位。

比较策略时应使用相同的评估集和 Top K，并保持文档库一致。内置数据仅用于演示，不代表真实业务效果。

## API

服务启动后可访问 `http://127.0.0.1:8000/docs` 查看完整接口。主要接口包括：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 服务状态 |
| `GET` / `POST` | `/api/documents` | 文档列表 / 上传 |
| `POST` | `/api/demo/load` | 载入演示资料 |
| `GET` / `POST` | `/api/models` | 查看 / 添加对话模型 |
| `GET` / `POST` | `/api/embedding-models` | 查看 / 添加向量模型 |
| `POST` | `/api/embedding-models/{id}/test` | 测试向量模型和输出维度 |
| `POST` | `/api/embedding-models/{id}/activate` | 异步重建索引并切换模型 |
| `GET` | `/api/embedding-models/switch/status` | 查看切换进度和结果 |
| `POST` | `/api/search` | 关键词、向量或混合检索 |
| `POST` | `/api/chat` | 知识库问答，可指定 `model_id` |
| `POST` | `/api/evaluations/datasets/business` | 导入业务评估集 |
| `POST` / `GET` | `/api/evaluations/runs` | 发起 / 查看评估任务 |

配置 `APP_ACCESS_KEY` 后，除健康检查外的 `/api/` 请求需携带 `X-Access-Key` 请求头。直接调用 `/api/search` 或评估接口时，如果未部署重排后端，应在请求中明确设置 `"rerank": false`。

## 项目结构

```text
app/                  服务、文档解析、检索、模型、记忆和评估逻辑
app/stores/           本地及 Elasticsearch 存储实现
frontend/             知识库网页
sample_data/          虚构演示文档和问题
launcher.py           Windows 图形启动器
启动知识库.bat        Windows 启动入口
.env.example          配置模板
docker-compose.yml    应用、Elasticsearch、Redis 和重排服务
requirements.txt      Python 依赖
```

## 数据与部署说明

- `.env` 和默认 `data/` 已加入 Git 忽略规则。页面保存的模型密钥存放在 `data/model_profiles.json`，请妥善保护数据目录；自定义数据目录时也需避免将其提交到版本库。
- Compose 配置用于本机体验，Elasticsearch 未启用安全认证。当前应用使用共享访问密钥；正式部署需要根据环境完善认证、权限、传输加密和备份。
- 仓库未提供百万级文档的压力测试或真实业务效果报告，实际延迟、容量及召回提升需使用目标数据和部署环境验证。
