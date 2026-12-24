"""LLM adapters: a deterministic offline ScriptedLLM and an Anthropic Claude adapter.

Every agent talks to an ``LLM`` through ``complete(LLMRequest)``. The request
carries both a natural-language prompt (used by Claude) and a structured
``payload`` (used by the scripted model). Both back-ends must return text in
the same format (JSON for planner/researcher, Markdown for writer), so the
agents' parsing and validation code is identical in both modes.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .text import estimate_tokens, split_sentences, tokenize

CLAUDE_MODEL = "claude-sonnet-5-5"

# USD per 1M tokens (input, output). Used by the cost-accounting stub.
PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "scripted": (0.0, 0.0),
}


@dataclass
class LLMRequest:
    role: str  # planner | researcher | writer
    system: str
    prompt: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLM(Protocol):
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Cost / token accounting
# --------------------------------------------------------------------------- #
@dataclass
class UsageTracker:
    reference_model: str = CLAUDE_MODEL
    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(self, agent: str, resp: LLMResponse) -> dict[str, Any]:
        pin, pout = PRICING_PER_MTOK.get(resp.model, PRICING_PER_MTOK[self.reference_model])
        rin, rout = PRICING_PER_MTOK[self.reference_model]
        entry = {
            "agent": agent,
            "model": resp.model,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost_usd": (resp.input_tokens * pin + resp.output_tokens * pout) / 1e6,
            # What the same token volume would cost on the reference Claude model.
            "reference_cost_usd": (resp.input_tokens * rin + resp.output_tokens * rout) / 1e6,
        }
        self.calls.append(entry)
        return entry

    @property
    def total_tokens(self) -> int:
        return sum(c["input_tokens"] + c["output_tokens"] for c in self.calls)

    def summary(self) -> dict[str, Any]:
        by_agent: dict[str, dict[str, float]] = {}
        for c in self.calls:
            a = by_agent.setdefault(c["agent"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
            a["calls"] += 1
            a["input_tokens"] += c["input_tokens"]
            a["output_tokens"] += c["output_tokens"]
            a["cost_usd"] += c["cost_usd"]
        return {
            "llm_calls": len(self.calls),
            "input_tokens": sum(c["input_tokens"] for c in self.calls),
            "output_tokens": sum(c["output_tokens"] for c in self.calls),
            "total_tokens": self.total_tokens,
            "cost_usd": round(sum(c["cost_usd"] for c in self.calls), 6),
            "reference_model": self.reference_model,
            "reference_cost_usd": round(sum(c["reference_cost_usd"] for c in self.calls), 6),
            "by_agent": by_agent,
        }


# --------------------------------------------------------------------------- #
# Scripted (deterministic, offline) LLM
# --------------------------------------------------------------------------- #
ASPECTS: list[tuple[tuple[str, ...], str]] = [
    (("size", "big", "grow", "growth", "demand", "sale", "unit", "forecast", "outlook"),
     "What is the size of {topic} in units sold, its sales growth and its forecast?"),
    (("competitor", "competition", "player", "share", "supplier", "landscape"),
     "Who are the main competitors in {topic} and what market share do they hold?"),
    (("price", "pricing", "cost", "subscription", "afford"),
     "What are typical prices and subscription costs in {topic}, and how popular are subscriptions?"),
    (("regulation", "rule", "policy", "law", "city", "grant", "zone"),
     "Which national regulations and city policies affect {topic}?"),
    (("risk", "headwind", "threat", "bottleneck", "challenge"),
     "What are the main risks and headwinds for {topic}?"),
    (("maintenance", "repair", "service", "workshop", "downtime"),
     "What maintenance and repair capacity exists for {topic}?"),
    (("battery", "range", "charging", "swap", "technology", "depot"),
     "How do battery range, swapping and charging infrastructure affect {topic}?"),
    (("customer", "fleet", "manager", "buyer", "adopt", "adoption", "delivery", "operator", "survey"),
     "What do fleet buyers value and why do delivery operators adopt {topic}?"),
    (("import", "supply", "lead", "assembly", "chain"),
     "How dependent is {topic} on imports and what are supply lead times?"),
    (("financing", "leasing", "lease", "insurance", "theft", "loan"),
     "What financing, leasing and insurance options exist for {topic}?"),
]
DEFAULT_TOPIC = "the Veloria e-cargo bike market"
TOPIC_TOKENS = frozenset(tokenize(DEFAULT_TOPIC + " e-cargo bikes"))


class ScriptedLLM:
    """Deterministic stand-in for an LLM so the pipeline runs and is testable offline.

    It is *not* intelligent: planning uses keyword-to-aspect templates, evidence
    extraction uses term overlap, and writing stitches verbatim evidence into
    cited sentences. ``inject_draft_errors`` makes the first draft contain one
    uncited claim and one mis-cited claim so that the Critic -> revision loop is
    exercised on every run (a realistic failure mode for real LLM writers).
    """

    model = "scripted"

    def __init__(self, inject_draft_errors: bool = True, max_subquestions: int = 4):
        self.inject_draft_errors = inject_draft_errors
        self.max_subquestions = max_subquestions

    def complete(self, request: LLMRequest) -> LLMResponse:
        handler = {"planner": self._plan, "researcher": self._extract, "writer": self._write}.get(request.role)
        if handler is None:
            raise LLMError(f"scripted LLM has no behaviour for role {request.role!r}")
        text = handler(request.payload)
        return LLMResponse(text, estimate_tokens(request.system + request.prompt), estimate_tokens(text), self.model)

    # -- planner -------------------------------------------------------------
    def _plan(self, p: dict[str, Any]) -> str:
        q_tokens = set(tokenize(p["question"]))
        subs = []
        for keys, template in ASPECTS:
            if q_tokens & {tokenize(k)[0] for k in keys}:
                subs.append(template.format(topic=DEFAULT_TOPIC))
        if not subs:  # generic decomposition for vague questions
            subs = [ASPECTS[0][1], ASPECTS[1][1], ASPECTS[4][1]]
            subs = [s.format(topic=DEFAULT_TOPIC) for s in subs]
        return json.dumps({"sub_questions": subs[: self.max_subquestions]})

    # -- researcher ----------------------------------------------------------
    def _extract(self, p: dict[str, Any]) -> str:
        q = set(tokenize(p["sub_question"])) - TOPIC_TOKENS
        cands = []
        for rank, passage in enumerate(p["passages"]):
            for sent in split_sentences(passage["text"]):
                overlap = len(q & set(tokenize(sent)))
                if overlap:
                    cands.append((overlap, -rank, passage["source_id"], sent))
        cands.sort(key=lambda c: (-c[0], -c[1]))
        per_source: dict[str, int] = {}
        out = []
        for _, _, sid, sent in cands:
            if per_source.get(sid, 0) >= p.get("max_per_source", 2):
                continue
            per_source[sid] = per_source.get(sid, 0) + 1
            out.append({"source_id": sid, "quote": sent})
            if len(out) >= p.get("max_evidence", 4):
                break
        return json.dumps({"evidence": out})

    # -- writer --------------------------------------------------------------
    def _write(self, p: dict[str, Any]) -> str:
        cite = p["citation_numbers"]  # source_id -> n

        def cited(quote: str, n: int) -> str:
            return f"{quote.rstrip('.!? ')} [{n}]."

        used: set[str] = set()
        sections = []
        for sec in p["sections"]:  # drop quotes already used in an earlier section
            evs = [ev for ev in sec["evidence"] if ev["quote"] not in used]
            used.update(ev["quote"] for ev in evs)
            sections.append({"sub_question": sec["sub_question"], "evidence": evs})

        lines = [f"# Briefing: {p['question']}", "", "## Executive summary", ""]
        summary = [cited(s["evidence"][0]["quote"], cite[s["evidence"][0]["source_id"]])
                   for s in sections if s["evidence"]]
        draft_errors = self.inject_draft_errors and p.get("revision", 0) == 0
        if draft_errors:
            summary.append("The market is certain to dominate urban logistics within five years.")
        lines.append(" ".join(summary) if summary else "> No supporting evidence was found in the corpus.")
        for i, sec in enumerate(sections):
            lines += ["", f"## {sec['sub_question']}", ""]
            if not sec["evidence"]:
                lines.append("> Evidence gap: the corpus does not answer this sub-question.")
                continue
            sents = [cited(ev["quote"], cite[ev["source_id"]]) for ev in sec["evidence"]]
            if draft_errors and i == 0 and len(cite) > 1:
                # Mis-cite a reworded claim to a different (wrong) source.
                ev = sec["evidence"][0]
                wrong = next(n for sid, n in sorted(cite.items(), key=lambda x: x[1]) if sid != ev["source_id"])
                sents.append(cited(_reword(ev["quote"]), wrong))
            lines.append(" ".join(sents))
        return "\n".join(lines) + "\n"


def _reword(sentence: str) -> str:
    return "Notably, " + sentence[0].lower() + sentence[1:]


# --------------------------------------------------------------------------- #
# Anthropic Claude adapter (only used when ANTHROPIC_API_KEY is set; never in tests)
# --------------------------------------------------------------------------- #
class AnthropicLLM:
    def __init__(self, model: str = CLAUDE_MODEL, max_tokens: int = 16000, timeout_s: float = 120.0):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set; use the scripted LLM instead")
        try:
            import anthropic  # imported lazily so the offline mode has no dependency
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise LLMError("pip install anthropic to use the Claude adapter") from exc
        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(timeout=timeout_s, max_retries=2)

    def complete(self, request: LLMRequest) -> LLMResponse:  # pragma: no cover - needs network
        resp = self._client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=request.system,
            messages=[{"role": "user", "content": request.prompt}],
            # Server-side fallback: if the model declines, the API reroutes by category.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise LLMError(f"{request.role}: model declined the request")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResponse(text, resp.usage.input_tokens, resp.usage.output_tokens, self.model)


def make_llm(kind: str = "auto", **kwargs: Any) -> LLM:
    """'scripted', 'anthropic', or 'auto' (Claude only if ANTHROPIC_API_KEY is set)."""
    if kind == "scripted" or (kind == "auto" and not os.environ.get("ANTHROPIC_API_KEY")):
        return ScriptedLLM(**{k: v for k, v in kwargs.items() if k in ("inject_draft_errors", "max_subquestions")})
    if kind in ("anthropic", "auto"):
        return AnthropicLLM(**{k: v for k, v in kwargs.items() if k in ("model", "max_tokens", "timeout_s")})
    raise ValueError(f"unknown llm kind {kind!r}")
