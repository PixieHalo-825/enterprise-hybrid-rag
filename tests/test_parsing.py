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
