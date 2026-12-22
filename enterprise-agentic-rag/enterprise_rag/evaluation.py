"""Evaluation and ablation: python -m enterprise_rag.evaluation [dataset.json]

Metrics: Hit@k and MRR for retrieval; answer accuracy (expected substring),
correct-abstention rate and access leaks for the full pipeline.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from .cli import DEMO_USERS
from .config import Settings
from .models import Principal
from .service import RAGService

ROOT = Path(__file__).resolve().parent.parent
MODES = {
    "bm25": dict(use_vector=False, use_graph=False),
    "vector": dict(use_bm25=False, use_graph=False),
    "hybrid": dict(use_graph=False),
    "hybrid+graph": dict(),
}


def run(dataset: str | Path = ROOT / "data" / "eval.json") -> dict:
    cases = json.loads(Path(dataset).read_text())
    users = {n: Principal(n, frozenset(r), c) for n, r, c in DEMO_USERS}
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(db_path=str(Path(tmp) / "eval.db"))
        service = RAGService(settings)
        service.ingest_manifest(ROOT / "data" / "sample" / "manifest.json")
        k = settings.top_k
        report: dict = {"retrieval": {}}
        answerable = [c for c in cases if c.get("expected_source")]
        for mode, flags in MODES.items():
            for rerank in (False, True):
                hit_count, mrr = 0, 0.0
                for case in answerable:
                    hits = service.retriever.search(case["question"], users[case["user"]],
                                                    settings.candidates, **flags)
                    hits = (service.agent.reranker.rerank(case["question"], hits, k)
                            if rerank else hits[:k])
                    sources = [h.chunk.source for h in hits]
                    if case["expected_source"] in sources:
                        hit_count += 1
                        mrr += 1 / (sources.index(case["expected_source"]) + 1)
                name = mode + ("+rerank" if rerank else "")
                report["retrieval"][name] = {f"hit@{k}": round(hit_count / len(answerable), 3),
                                             "mrr": round(mrr / len(answerable), 3)}
        correct = abstain_ok = leaks = 0
        unanswerable = len(cases) - len(answerable)
        failures = []
        for case in cases:
            result = service.ask(case["question"], users[case["user"]])
            forbidden = case.get("forbidden", [])
            blob = json.dumps(result.to_dict()).lower()
            leaks += any(f.lower() in blob for f in forbidden)
            if case.get("expected_source"):
                ok = case["expected_answer"].lower() in result.answer.lower()
                correct += ok
            else:
                ok = result.abstained
                abstain_ok += ok
            if not ok:
                failures.append({"question": case["question"], "got": result.answer})
        report["pipeline"] = {
            "answer_accuracy": round(correct / len(answerable), 3),
            "correct_abstention": round(abstain_ok / unanswerable, 3) if unanswerable else None,
            "access_leaks": leaks, "cases": len(cases), "failures": failures}
        return report


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:2]), indent=2))
