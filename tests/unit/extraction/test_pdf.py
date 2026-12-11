import pytest
from reportlab.pdfgen import canvas

from app.services.extraction.pdf import PDFExtractor


def test_extracts_text_from_pdf_file(tmp_path):
    file_path = tmp_path / "document.pdf"

    pdf = canvas.Canvas(str(file_path))
    pdf.drawString(50, 750, "Technical documentation")
    pdf.save()

    extractor = PDFExtractor()
    result = extractor.extract(file_path)

    assert "Technical documentation" in result


def test_returns_empty_string_for_pdf_without_text(tmp_path):
    file_path = tmp_path / "empty.pdf"

    pdf = canvas.Canvas(str(file_path))
    pdf.showPage()
    pdf.save()

    extractor = PDFExtractor()
    result = extractor.extract(file_path)

    assert result == ""


def test_raises_file_not_found_error_for_missing_pdf(tmp_path):
    file_path = tmp_path / "missing.pdf"

    extractor = PDFExtractor()

    with pytest.raises(FileNotFoundError):
        extractor.extract(file_path)

