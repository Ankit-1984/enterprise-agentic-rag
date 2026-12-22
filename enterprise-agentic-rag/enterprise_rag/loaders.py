"""File loaders for .txt, .md, .pdf and .docx."""
from __future__ import annotations

from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}


def load_text(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext or '(none)'}")
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if ext == ".docx":
        import docx
        document = docx.Document(str(path))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            parts += [" | ".join(c.text for c in row.cells) for row in table.rows]
        return "\n\n".join(p for p in parts if p.strip())
    return path.read_text(encoding="utf-8", errors="replace")
