import pymupdf
import pytest

from app.parsing import parse_document


def create_pdf(include_text):
    with pymupdf.open() as pdf:
        if include_text:
            page = pdf.new_page()
            page.insert_text((72, 72), "Searchable text")
        scan = pdf.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pixmap.clear_with(255)
        scan.insert_image(pymupdf.Rect(20, 20, 120, 120), stream=pixmap.tobytes("png"))
        return pdf.tobytes()


def test_partial_scanned_pdf_keeps_searchable_pages(settings):
    document, chunks = parse_document("mixed.pdf", create_pdf(True), settings)
    assert document.pages == 2
    assert document.skipped_scanned_pages == [2]
    assert [chunk.page for chunk in chunks] == [1]
    assert "Searchable text" in chunks[0].text


def test_scanned_only_pdf_requires_ocr(settings):
    with pytest.raises(ValueError, match="OCR"):
        parse_document("scanned.pdf", create_pdf(False), settings)


def test_text_parser_rejects_wrong_encoding(settings):
    with pytest.raises(ValueError, match="UTF-8"):
        parse_document("bad.txt", b"\xff", settings)


def test_word_and_excel_preserve_headings_and_table_values(settings):
    from io import BytesIO

    from docx import Document as WordDocument
    from openpyxl import Workbook

    word = WordDocument()
    word.add_heading("Policy coverage", level=1)
    word.add_paragraph("Coverage applies to employee injuries.")
    table = word.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("Risk", "Limit"), ("Injury", "10000")], strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    buffer = BytesIO()
    word.save(buffer)
    _, chunks = parse_document("policy.docx", buffer.getvalue(), settings)
    joined = "\n".join(chunk.text for chunk in chunks)
    assert "Policy coverage" in joined and "employee injuries" in joined and "| Injury | 10000 |" in joined

    workbook = Workbook()
    workbook.active.title = "Policy"
    workbook.active.append(["Risk", "Limit"])
    workbook.active.append(["Injury", 10000])
    workbook.create_sheet("Coverage").append(["Employee", "Covered"])
    buffer = BytesIO()
    workbook.save(buffer)
    document, chunks = parse_document("policy.xlsx", buffer.getvalue(), settings)
    assert document.pages == 2
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert any("| Injury | 10000 |" in chunk.text for chunk in chunks)
    assert any("Coverage" in chunk.text and "Covered" in chunk.text for chunk in chunks)
