import hashlib
import re
from bisect import bisect_right
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from threading import Lock
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.domain import Chunk, Document

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".docx", ".xlsx"}
PDF_LOCK = Lock()


def table_markdown(rows):
    cells = [
        [" " if value is None else " ".join(str(value).split()).replace("|", r"\|") for value in row]
        for row in rows
    ]
    cells = [row for row in cells if any(cell.strip() for cell in row)]
    if not cells:
        return ""
    width = max(len(row) for row in cells)
    while width and not any(row[width - 1].strip() for row in cells if len(row) >= width):
        width -= 1
    lines = ["| " + " | ".join((row + [""] * width)[:width]) + " |" for row in cells]
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


def read_pdf(content):
    import pymupdf

    blocks = []
    scanned_pages = []
    try:
        with PDF_LOCK, pymupdf.open(stream=content, filetype="pdf") as document:
            if document.needs_pass:
                raise ValueError("请先移除 PDF 密码")
            for page_number, page in enumerate(document, start=1):
                layout = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
                lines = [line for block in layout["blocks"] for line in block.get("lines", [])]
                if not any(span["text"].strip() for line in lines for span in line["spans"]):
                    if page.get_images(full=True):
                        scanned_pages.append(page_number)
                    continue
                tables = [(table.bbox, table_markdown(table.extract())) for table in page.find_tables().tables]
                tables = [(bbox, text) for bbox, text in tables if text]
                items = [(bbox, text, True) for bbox, text in tables]
                for line in lines:
                    outside = []
                    for span in line["spans"]:
                        left, top, right, bottom = span["bbox"]
                        x, y = (left + right) / 2, (top + bottom) / 2
                        if not any(x0 <= x <= x1 and y0 <= y <= y1 for (x0, y0, x1, y1), _ in tables):
                            outside.append(span["text"])
                    if text := "".join(outside).strip():
                        items.append((line["bbox"], text, False))
                items.sort(key=lambda item: (round(item[0][1], 1), item[0][0]))
                blocks.extend((page_number, (), text, table) for _, text, table in items)
            return len(document), scanned_pages, blocks
    except pymupdf.FileDataError as exc:
        raise ValueError("PDF 文件无效或已损坏") from exc


def heading_path(headings, level, title):
    for key in tuple(headings):
        if key >= level:
            del headings[key]
    headings[level] = title.strip()


def read_markdown(text):
    headings = {}
    buffer = []
    fence = ""
    for line in text.splitlines():
        stripped = line.lstrip()
        if match := re.match(r"(`{3,}|~{3,})", stripped):
            delimiter = match[1]
            if not fence:
                fence = delimiter
            elif delimiter.startswith(fence) and not stripped[len(delimiter):].strip():
                fence = ""
        elif not fence and (match := re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)):
            if buffer:
                yield 1, tuple(headings.values()), "\n".join(buffer), False
                buffer.clear()
            heading_path(headings, len(match[1]), match[2])
            continue
        buffer.append(line)
    if buffer:
        yield 1, tuple(headings.values()), "\n".join(buffer), False


def read_word(content):
    from docx import Document as WordDocument
    from docx.opc.exceptions import PackageNotFoundError
    from docx.text.paragraph import Paragraph
    from lxml.etree import XMLSyntaxError

    blocks = []
    headings = {}
    try:
        document = WordDocument(BytesIO(content))
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                if not item.text.strip():
                    continue
                style = item.style
                match = re.fullmatch(r"Heading([1-9])", style.style_id) if style else None
                if match:
                    heading_path(headings, int(match[1]), item.text)
                else:
                    blocks.append((1, tuple(headings.values()), item.text, False))
            else:
                if table := table_markdown([cell.text for cell in row.cells] for row in item.rows):
                    blocks.append((1, tuple(headings.values()), table, True))
    except (BadZipFile, PackageNotFoundError, KeyError, ValueError, XMLSyntaxError) as exc:
        raise ValueError("Word 文件无效或已损坏") from exc
    return blocks


def read_excel(content):
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    blocks = []
    try:
        workbook = load_workbook(BytesIO(content), read_only=True, data_only=True, keep_links=False)
        try:
            for page, sheet in enumerate(workbook.worksheets, start=1):
                if table := table_markdown(sheet.iter_rows(values_only=True)):
                    blocks.append((page, (sheet.title,), table, True))
            return len(workbook.worksheets), blocks
        finally:
            workbook.close()
    except (BadZipFile, InvalidFileException, KeyError, ValueError, ParseError) as exc:
        raise ValueError("Excel 文件无效或已损坏") from exc


def split_blocks(blocks, filename, settings):
    pending = []
    headings = ()

    def prefix(path):
        return " > ".join((filename, *path)) + "\n\n" if path else ""

    def splitter(size):
        return RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=min(settings.chunk_overlap, size - 1), add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "；", ". ", " ", ""],
        )

    def prose():
        if not pending:
            return
        pages, texts = zip(*pending, strict=True)
        positions = []
        offset = 0
        for value in texts:
            positions.append(offset)
            offset += len(value) + 1
        label = prefix(headings)
        for document in splitter(max(100, settings.chunk_size - len(label))).create_documents(["\n".join(texts)]):
            start = document.metadata["start_index"]
            end = start + len(document.page_content) - 1
            yield pages[bisect_right(positions, start) - 1], pages[bisect_right(positions, end) - 1], label + document.page_content

    for page, path, text, is_table in blocks:
        text = text.strip()
        if not text:
            continue
        if path != headings or is_table:
            yield from prose()
            pending.clear()
            headings = path
        if not is_table:
            pending.append((page, text))
            continue
        label = prefix(headings)
        lines = text.splitlines()
        header = "\n".join(lines[:2])
        rows = []
        size = len(label) + len(header)
        for row in lines[2:]:
            if rows and size + len(row) + 1 > settings.chunk_size:
                yield page, page, label + "\n".join([header] + rows)
                rows = []
                size = len(label) + len(header)
            rows.append(row)
            size += len(row) + 1
        yield page, page, label + "\n".join([header] + rows)
    yield from prose()


def validate_upload(filename: str, size: int, settings: Settings):
    safe_name = Path(filename.replace("\\", "/")).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("仅支持 PDF、TXT、Markdown、Word（.docx）和 Excel（.xlsx）文件")
    if not size or size > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"文件为空或超过 {settings.max_upload_mb} MB")

    return safe_name


def parse_document(filename: str, content: bytes, settings: Settings, document_id: str | None = None):
    safe_name = validate_upload(filename, len(content), settings)
    suffix = Path(safe_name).suffix.lower()
    scanned_pages = []
    page_count = 1
    if suffix == ".pdf":
        page_count, scanned_pages, blocks = read_pdf(content)
    elif suffix == ".docx":
        blocks = read_word(content)
    elif suffix == ".xlsx":
        page_count, blocks = read_excel(content)
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("文本文件必须使用 UTF-8 编码") from exc
        blocks = read_markdown(text) if suffix == ".md" else [(1, (), text, False)]

    digest = hashlib.sha256(content).hexdigest()
    document_id = document_id or f"doc-{digest[:24]}"
    chunks = [
        Chunk(id=f"{document_id}-{ordinal:05d}", document_id=document_id, filename=safe_name,
              page=start, page_end=end if end > start else None, ordinal=ordinal, text=text)
        for ordinal, (start, end, text) in enumerate(split_blocks(blocks, safe_name, settings))
    ]
    if not chunks:
        if suffix == ".pdf":
            raise ValueError("文件没有可提取的文字；扫描件需要先进行 OCR")
        raise ValueError("文件没有可提取的文字或表格数据")
    document = Document(
        id=document_id, filename=safe_name, sha256=digest,
        created_at=datetime.now(UTC).isoformat(), pages=page_count,
        chunk_count=len(chunks), embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        embedding_endpoint_hash=settings.embedding_endpoint_hash(), size_bytes=len(content),
        skipped_scanned_pages=scanned_pages,
    )
    return document, chunks
