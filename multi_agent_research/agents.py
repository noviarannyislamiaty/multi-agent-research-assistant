"""The four agents: Planner, Researcher, Writer and Critic."""
from __future__ import annotations

import json
import re
from typing import Any

from .corpus import Document
from .llm import LLM, LLMRequest, LLMResponse
from .retrieval import BM25Retriever
from .state import Blackboard, Claim, Critique, Evidence
from .text import split_sentences, tokenize


def _parse_json(text: str) -> Any:
    """Parse JSON, tolerating a ```json fenced block around it."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return json.loads(m.group(1) if m else text)


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


class Agent:
    name = "agent"

    def __init__(self, llm: LLM):
        self.llm = llm
        self.last_response: LLMResponse | None = None

    def _call(self, system: str, prompt: str, payload: dict[str, Any]) -> str:
        self.last_response = self.llm.complete(LLMRequest(self.name, system, prompt, payload))
        return self.last_response.text


# --------------------------------------------------------------------------- #
class PlannerAgent(Agent):
    name = "planner"
    SYSTEM = (
        "You are a research planner at a consulting firm. Break the client's question into 2-4 "
        "focused, answerable sub-questions. Reply with JSON only: {\"sub_questions\": [\"...\"]}."
    )

    def __init__(self, llm: LLM, max_subquestions: int = 4):
        super().__init__(llm)
        self.max_subquestions = max_subquestions

    def run(self, board: Blackboard) -> list[str]:
        text = self._call(self.SYSTEM, f"Client question: {board.question}", {"question": board.question})
        try:
            subs = [s.strip() for s in _parse_json(text)["sub_questions"] if str(s).strip()]
        except (ValueError, KeyError, TypeError):
            subs = []
        if not subs:  # fall back to answering the question as-is
            subs = [board.question]
        board.sub_questions = list(dict.fromkeys(subs))[: self.max_subquestions]
        return board.sub_questions


# --------------------------------------------------------------------------- #
class ResearcherAgent(Agent):
    name = "researcher"
    SYSTEM = (
        "You are a research analyst. From the passages, copy VERBATIM the sentences that answer the "
        "sub-question. Never paraphrase or add facts. Reply with JSON only: "
        "{\"evidence\": [{\"source_id\": \"B01\", \"quote\": \"...\"}]}."
    )

    def __init__(self, llm: LLM, retriever: BM25Retriever, top_k: int = 3, max_evidence: int = 4):
        super().__init__(llm)
        self.retriever = retriever
        self.top_k = top_k
        self.max_evidence = max_evidence
        self._docs = {d.doc_id: d for d in retriever.docs}

    def run(self, board: Blackboard, idx: int, top_k: int | None = None, query_suffix: str = "") -> list[Evidence]:
        sub_q = board.sub_questions[idx]
        query = f"{sub_q} {query_suffix}".strip()
        hits = self.retriever.search(query, k=top_k or self.top_k)
        board.retrieved[idx] = [h.doc.doc_id for h in hits]
        passages = [{"source_id": h.doc.doc_id, "title": h.doc.title, "text": h.doc.text} for h in hits]
        prompt = f"Sub-question: {sub_q}\n" + (f"Context: {query_suffix}\n" if query_suffix else "") + "\nPassages:\n" + "\n\n".join(
            f"[{p['source_id']}] {p['title']}\n{p['text']}" for p in passages
        )
        text = self._call(self.SYSTEM, prompt, {
            "sub_question": query, "passages": passages, "max_evidence": self.max_evidence,
        })
        scores = {h.doc.doc_id: h.score for h in hits}
        board.evidence = [e for e in board.evidence if e.sub_question_index != idx]
        new = []
        for item in self._parse(text):
            doc = self._docs.get(item.get("source_id", ""))
            quote = str(item.get("quote", "")).strip()
            # Guardrail: evidence must be a verbatim span of a retrieved document.
            if doc is None or doc.doc_id not in scores or not quote or _norm(quote) not in _norm(doc.text):
                continue
            new.append(Evidence(f"E{idx + 1}.{len(new) + 1}", idx, doc.doc_id, doc.title, quote,
                                round(scores[doc.doc_id], 4)))
            if len(new) >= self.max_evidence:
                break
        board.evidence.extend(new)
        return new

    @staticmethod
    def _parse(text: str) -> list[dict[str, Any]]:
        try:
            data = _parse_json(text)
            return [e for e in data.get("evidence", []) if isinstance(e, dict)]
        except (ValueError, AttributeError):
            return []


# --------------------------------------------------------------------------- #
class WriterAgent(Agent):
    name = "writer"
    SYSTEM = (
        "You are a consultant writing a client briefing in Markdown. Use ONLY the evidence given. "
        "Every factual sentence must end with its citation number(s) like [1] or [1][3], using the "
        "numbers in the source table. Start with '# Briefing: <question>', then '## Executive summary', "
        "then one '## <sub-question>' section each. Do not write a Sources section; it is appended "
        "automatically. If reviewer feedback is given, fix every flagged sentence."
    )

    def run(self, board: Blackboard, feedback: list[Claim] | None = None) -> str:
        sources = board.cited_sources()
        cite = {sid: i + 1 for i, sid in enumerate(sources)}
        sections = [
            {"sub_question": q, "evidence": [{"source_id": e.source_id, "quote": e.quote} for e in board.evidence_for(i)]}
            for i, q in enumerate(board.sub_questions)
        ]
        titles = {e.source_id: e.title for e in board.evidence}
        prompt = (
            f"Question: {board.question}\n\nSource table:\n"
            + "\n".join(f"[{cite[s]}] {s} - {titles[s]}" for s in sources)
            + "\n\nEvidence by sub-question:\n" + json.dumps(sections, indent=1)
        )
        if feedback:
            prompt += "\n\nReviewer flagged these sentences as unsupported; remove or fix them:\n" + "\n".join(
                f"- {c.text} ({c.reason})" for c in feedback)
        body = self._call(self.SYSTEM, prompt, {
            "question": board.question, "sections": sections, "citation_numbers": cite,
            "revision": len(board.drafts), "feedback": [c.text for c in feedback or []],
        })
        body = re.split(r"\n#+\s*Sources\b", body)[0].rstrip()
        refs = "\n".join(f"{cite[s]}. [{s}] {titles[s]}" for s in sources)
        report = f"{body}\n\n## Sources\n\n{refs}\n"
        board.drafts.append(report)
        return report


# --------------------------------------------------------------------------- #
class CriticAgent:
    """Rule-based, verifiable critic (no LLM): checks each claim's citations.

    A claim is any sentence in the report body outside headings, block quotes
    and the Sources section. It is *supported* if it cites at least one valid
    source number and at least ``min_overlap`` of its content tokens appear in
    the evidence quotes taken from the cited source(s).
    """

    name = "critic"
    _CITE_RE = re.compile(r"\[(\d+)\]")

    def __init__(self, min_overlap: float = 0.6):
        self.min_overlap = min_overlap

    @staticmethod
    def extract_claims(report: str) -> list[str]:
        body = re.split(r"\n##\s*Sources\b", report)[0]
        claims = []
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", ">")):
                continue
            line = re.sub(r"^[-*]\s+|^\d+\.\s+", "", line)
            # Move citations that trail the full stop ("... end. [1]") inside the sentence.
            line = re.sub(r"([.!?])\s*((?:\[\d+\])+)", r" \2\1", line)
            claims.extend(s for s in split_sentences(line) if len(tokenize(s)) >= 3)
        return claims

    def review(self, board: Blackboard, report: str) -> Critique:
        sources = board.cited_sources()
        quotes_by_source: dict[str, list[str]] = {}
        for e in board.evidence:
            quotes_by_source.setdefault(e.source_id, []).append(e.quote)
        claims = []
        for text in self.extract_claims(report):
            nums = [int(n) for n in self._CITE_RE.findall(text)]
            bare = self._CITE_RE.sub("", text)
            if not nums:
                claims.append(Claim(text, nums, False, "no citation"))
                continue
            if any(n < 1 or n > len(sources) for n in nums):
                claims.append(Claim(text, nums, False, "citation number not in source list"))
                continue
            support = set()
            for n in nums:
                for q in quotes_by_source.get(sources[n - 1], []):
                    support |= set(tokenize(q))
            toks = set(tokenize(bare))
            overlap = len(toks & support) / len(toks) if toks else 0.0
            ok = overlap >= self.min_overlap
            claims.append(Claim(text, nums, ok, "" if ok else f"low overlap with cited evidence ({overlap:.2f})"))
        gaps = [i for i in range(len(board.sub_questions)) if not board.evidence_for(i)]
        passed = bool(claims) and all(c.supported for c in claims) and not gaps
        critique = Critique(len(board.critiques), passed, claims, gaps)
        board.critiques.append(critique)
        return critique
