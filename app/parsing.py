import hashlib
from datetime import datetime, timezone
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.domain import Chunk, Document


def parse_document(filename: str, content: bytes, settings: Settings, document_id: str | None = None):
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise ValueError("仅支持 PDF、TXT 和 Markdown 文件")
    if not content or len(content) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"文件为空或超过 {settings.max_upload_mb} MB")

    if suffix == ".pdf":
        import pymupdf

        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise ValueError("请先移除 PDF 密码")
                pages = []
                scanned_pages = []
                for index, page in enumerate(pdf, start=1):
                    text = page.get_text("text")
                    if not text.strip() and page.get_images(full=True):
                        scanned_pages.append(index)
                    pages.append((index, text))
                if scanned_pages:
                    page_numbers = "、".join(map(str, scanned_pages[:10]))
                    raise ValueError(f"PDF 第 {page_numbers} 页为扫描图像，请先进行 OCR")
        except pymupdf.FileDataError as exc:
            raise ValueError("PDF 文件无效或已损坏") from exc
    else:
        try:
            pages = [(1, content.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise ValueError("文本文件必须使用 UTF-8 编码") from exc

    if not any(text.strip() for _, text in pages):
        raise ValueError("文件没有可提取的文字；扫描件需要先进行 OCR")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", ". ", " ", ""],
    )
    digest = hashlib.sha256(content).hexdigest()
    document_id = document_id or f"doc-{digest[:24]}"
    safe_name = Path(filename.replace("\\", "/")).name
    chunks = []
    for page_number, page_text in pages:
        for text in splitter.split_text(page_text):
            if text.strip():
                ordinal = len(chunks)
                chunks.append(Chunk(
                    id=f"{document_id}-{ordinal:05d}", document_id=document_id,
                    filename=safe_name, page=page_number, ordinal=ordinal, text=text.strip(),
                ))
    document = Document(
        id=document_id, filename=safe_name, sha256=digest,
        created_at=datetime.now(timezone.utc).isoformat(), pages=len(pages),
        chunk_count=len(chunks), embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        embedding_endpoint_hash=settings.embedding_endpoint_hash(), size_bytes=len(content),
    )
    return document, chunks

