"""Tokenisation and sentence splitting."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""a about all also an and any are as at be been being but by can could did do
does for from had has have he her his how i if in into is it its may me might must my of on or our
she should so some such than that the their them then there these they this those to was we were
what when where which who whom why will with would you your much many give tell please explain
describe list according""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])|\n{2,}|\n(?=\s*(?:[-*#]|\d+\.)\s)")


def stem(token: str) -> str:
    """A deliberately light suffix stripper (keeps behaviour predictable)."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3 and not token.endswith("ss"):
            token = token[: -len(suffix)]
            break
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def keywords(text: str) -> set[str]:
    return set(tokenize(text))


def split_sentences(text: str) -> list[str]:
    out = []
    for part in _SENT.split(text):
        part = re.sub(r"\s+", " ", part or "").strip(" -*")
        if part and not part.startswith("#"):
            out.append(part)
    return out
