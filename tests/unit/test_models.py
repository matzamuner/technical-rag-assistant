from app.models.document import Chunk, Document


def test_document_initializes_with_unique_id():
    document_a = Document(filename="guide.pdf", file_type="pdf")
    document_b = Document(filename="guide.pdf", file_type="pdf")

    assert document_a.id != document_b.id
    assert document_a.filename == "guide.pdf"
    assert document_a.file_type == "pdf"


def test_document_initializes_with_empty_chunks():
    document = Document(filename="guide.pdf", file_type="pdf")

    assert document.chunks == []


def test_documents_have_independent_chunk_lists():
    document_a = Document(filename="a.pdf", file_type="pdf")
    document_b = Document(filename="b.pdf", file_type="pdf")

    document_a.chunks.append(
        Chunk(
            document_id=document_a.id,
            index=0,
            text="First chunk",
        )
    )

    assert len(document_a.chunks) == 1
    assert document_b.chunks == []


def test_chunk_initializes_with_unique_id():
    document_id = Document(
        filename="guide.pdf",
        file_type="pdf",
    ).id

    chunk_a = Chunk(
        document_id=document_id,
        index=0,
        text="First chunk",
    )

    chunk_b = Chunk(
        document_id=document_id,
        index=1,
        text="Second chunk",
    )

    assert chunk_a.id != chunk_b.id
    assert chunk_a.document_id == document_id
    assert chunk_a.index == 0
    assert chunk_a.text == "First chunk"