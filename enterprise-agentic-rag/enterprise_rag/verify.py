"""Citation verification: every claim must be supported by the source it cites."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text import keywords, split_sentences

_MARK = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class Verification:
    text: str              # only the supported claims
    cited: list[int]       # source numbers that survived
    support: float         # supported claims / all claims
    rejected: list[str]


def _claims(draft: str) -> list[str]:
    # Move "sentence. [1]" to "sentence [1]." so markers stay with their claim.
    draft = re.sub(r"([.!?])((?:\s*\[\d+\])+)", r"\2\1", draft)
    return split_sentences(draft)


def verify(draft: str, passages: list[str], min_support: float, judge=None) -> Verification:
    kept, cited, rejected = [], set(), []
    claims = _claims(draft)
    for claim in claims:
        numbers = [int(n) for n in _MARK.findall(claim)]
        bare = _MARK.sub("", claim).strip()
        valid = [n for n in numbers if 1 <= n <= len(passages)]
        ok = bool(valid) and len(valid) == len(numbers)
        if ok:
            evidence = " ".join(passages[n - 1] for n in valid)
            terms = keywords(bare)
            overlap = len(terms & keywords(evidence)) / len(terms) if terms else 0.0
            # Figures are the costliest hallucination: each must appear in the evidence.
            figures_ok = set(_NUMBER.findall(bare)) <= set(_NUMBER.findall(evidence))
            ok = figures_ok and overlap >= (min_support if judge is None else 0.3)
            if ok and judge is not None:
                ok = judge(bare, evidence)
        if ok:
            kept.append(claim)
            cited.update(valid)
        else:
            rejected.append(claim)
    support = len(kept) / len(claims) if claims else 0.0
    return Verification(" ".join(kept), sorted(cited), support, rejected)
