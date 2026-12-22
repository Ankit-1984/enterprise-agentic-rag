"""Sentence-aware chunking with overlap."""
from __future__ import annotations

from .text import split_sentences


def chunk_text(text: str, max_words: int = 120, overlap: int = 30) -> list[str]:
    if max_words <= 0 or not 0 <= overlap < max_words:
        raise ValueError("need max_words > 0 and 0 <= overlap < max_words")
    units: list[str] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        # Hard-split run-on text (tables, badly extracted PDFs).
        units += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        n = len(unit.split())
        if current and size + n > max_words:
            chunks.append(_join(current))
            tail: list[str] = []
            kept = 0
            for prev in reversed(current):
                k = len(prev.split())
                if kept + k > overlap or kept + k + n > max_words:
                    break
                tail.insert(0, prev)
                kept += k
            current, size = tail, kept
        current.append(unit)
        size += n
    if current:
        chunks.append(_join(current))
    return chunks


def _join(sentences: list[str]) -> str:
    return " ".join(s if s[-1] in ".!?:;" else s + "." for s in sentences)
