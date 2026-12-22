"""Plain data objects shared across modules."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Principal:
    """An authenticated user. Every read path requires one."""
    username: str
    roles: frozenset[str]
    clearance: int = 0  # 0 public, 1 internal, 2 confidential, 3 restricted

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    source: str
    text: str
    position: int
    allowed_roles: frozenset[str]
    classification: int


@dataclass
class Hit:
    chunk: Chunk
    score: float
    origins: set[str] = field(default_factory=set)  # bm25 / vector / graph


@dataclass
class Citation:
    number: int
    chunk_id: str
    title: str
    source: str
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool
    abstained: bool
    support_score: float
    attempts: int
    trace: list[str]

    def to_dict(self) -> dict:
        return asdict(self)
