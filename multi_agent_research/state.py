"""Shared blackboard state and the JSON step trace."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Evidence:
    evidence_id: str
    sub_question_index: int
    source_id: str
    title: str
    quote: str
    retrieval_score: float


@dataclass
class Claim:
    text: str
    citations: list[int]
    supported: bool
    reason: str = ""


@dataclass
class Critique:
    revision: int
    passed: bool
    claims: list[Claim]
    gaps: list[int]  # indexes of sub-questions with no evidence

    @property
    def flagged(self) -> list[Claim]:
        return [c for c in self.claims if not c.supported]

    @property
    def citation_coverage(self) -> float:
        return sum(1 for c in self.claims if c.citations) / len(self.claims) if self.claims else 0.0

    @property
    def unsupported_rate(self) -> float:
        return len(self.flagged) / len(self.claims) if self.claims else 0.0


@dataclass
class Blackboard:
    """Single shared state object every agent reads from and writes to."""

    question: str
    sub_questions: list[str] = field(default_factory=list)
    retrieved: dict[int, list[str]] = field(default_factory=dict)  # subq index -> doc ids
    evidence: list[Evidence] = field(default_factory=list)
    drafts: list[str] = field(default_factory=list)
    critiques: list[Critique] = field(default_factory=list)
    final_report: str = ""
    status: str = "running"  # running | completed | stopped_by_guardrail | failed
    stop_reason: str = ""

    def evidence_for(self, idx: int) -> list[Evidence]:
        return [e for e in self.evidence if e.sub_question_index == idx]

    def cited_sources(self) -> list[str]:
        """Source ids in first-appearance order -> citation number = position + 1."""
        seen: list[str] = []
        for e in sorted(self.evidence, key=lambda e: (e.sub_question_index, e.evidence_id)):
            if e.source_id not in seen:
                seen.append(e.source_id)
        return seen

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["critiques"] = [
            {**asdict(c), "citation_coverage": c.citation_coverage, "unsupported_rate": c.unsupported_rate}
            for c in self.critiques
        ]
        return d


@dataclass
class TraceLog:
    """Append-only list of step events; serialisable to JSON."""

    events: list[dict[str, Any]] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter)

    def log(self, agent: str, action: str, **details: Any) -> dict[str, Any]:
        event = {
            "step": len(self.events) + 1,
            "t_ms": round((time.perf_counter() - self._t0) * 1000, 2),
            "agent": agent,
            "action": action,
            **details,
        }
        self.events.append(event)
        return event

    def to_json(self) -> str:
        return json.dumps(self.events, indent=2, default=str)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")
