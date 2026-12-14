from dataclasses import dataclass, field
from uuid import UUID, uuid4


@dataclass
class Chunk:
    document_id: UUID
    index: int
    text: str
    id: UUID = field(default_factory=uuid4)
    embedding: list[float] | None = None


@dataclass
class Document:
    filename: str
    file_type: str
    chunks: list[Chunk] = field(default_factory=list)
    id: UUID = field(default_factory=uuid4)
