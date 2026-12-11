import pytest

from app.services.extraction.exceptions import UnsupportedEncodingError
from app.services.extraction.txt import TXTExtractor


def test_extracts_text_from_txt_file(tmp_path):
    file_path = tmp_path / "document.txt"
    expected_text = "This is a technical document."

    file_path.write_text(expected_text, encoding="utf-8")

    extractor = TXTExtractor()
    result = extractor.extract(file_path)

    assert result == expected_text


def test_extracts_portuguese_characters(tmp_path):
    file_path = tmp_path / "document.txt"
    expected_text = "Configuração, documentação, informação"

    file_path.write_text(expected_text, encoding="utf-8")

    extractor = TXTExtractor()
    result = extractor.extract(file_path)

    assert result == expected_text


def test_extracts_empty_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    extractor = TXTExtractor()

    assert extractor.extract(file_path) == ""


def test_raises_error_for_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    extractor = TXTExtractor()

    with pytest.raises(FileNotFoundError):
        extractor.extract(file_path)


def test_raises_error_for_invalid_utf8(tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    extractor = TXTExtractor()

    with pytest.raises(UnsupportedEncodingError) as error:
        extractor.extract(file_path)

    assert "not valid UTF-8" in str(error.value)
