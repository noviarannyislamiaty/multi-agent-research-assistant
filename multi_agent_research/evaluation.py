"""Evaluation on a small labeled question set.

Metrics
-------
- retrieval recall@k: share of labeled relevant docs found in the union of the
  researchers' top-k retrievals for a question (also reported for a one-shot
  BM25 baseline on the raw question, to show what planning adds).
- citation coverage: share of claim sentences in the final report with >= 1 citation.
- unsupported-claim rate: share of claims the critic flags (first draft vs final).
- citation precision: share of cited sources that are in the labeled relevant set
  (lenient: briefs outside the label can still be legitimately useful).
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .orchestrator import Orchestrator

DEFAULT_QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"


def recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved) & set(relevant)) / len(set(relevant))


def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(orchestrator: Orchestrator, questions: list[dict[str, Any]]) -> dict[str, Any]:
    k = orchestrator.researcher.top_k
    rows = []
    for q in questions:
        res = orchestrator.run(q["question"])
        board = res.board
        first_round = []
        for i in range(len(board.sub_questions)):  # union over all sub-question retrievals
            first_round.extend(board.retrieved.get(i, []))
        baseline = [h.doc.doc_id for h in orchestrator.retriever.search(q["question"], k=k)]
        cited = board.cited_sources()
        m = res.metrics
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "status": board.status,
            "sub_questions": len(board.sub_questions),
            "recall_at_k": recall_at_k(first_round, q["relevant"]),
            "baseline_recall_at_k": recall_at_k(baseline, q["relevant"]),
            "citation_precision": (len(set(cited) & set(q["relevant"])) / len(cited)) if cited else 0.0,
            "citation_coverage": m["final_citation_coverage"] or 0.0,
            "unsupported_rate": m["final_unsupported_rate"] or 0.0,
            "first_draft_unsupported_rate": m["first_draft_unsupported_rate"] or 0.0,
            "revisions": m["revisions"],
            "steps": m["steps"],
            "tokens": res.usage["total_tokens"],
            "reference_cost_usd": res.usage["reference_cost_usd"],
        })
    agg_keys = ["recall_at_k", "baseline_recall_at_k", "citation_precision", "citation_coverage",
                "unsupported_rate", "first_draft_unsupported_rate", "revisions", "steps", "tokens",
                "reference_cost_usd"]
    summary = {f"mean_{key}": round(mean(r[key] for r in rows), 4) for key in agg_keys}
    summary.update(n_questions=len(rows), k=k, llm=orchestrator.llm.model,
                   completed=sum(r["status"] == "completed" for r in rows))
    return {"summary": summary, "per_question": rows}
