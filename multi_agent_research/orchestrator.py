"""Orchestrator: runs the agent graph over the shared blackboard with guardrails.

Graph (see docs/architecture.md for the LangGraph mapping):

    plan -> research(each sub-question) -> write -> critique
                ^                                      |
                |---- gap: re-research (wider k) ------|
                          write(revise) <--- flagged --|
                                                       v
                                                    finalize
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .agents import CriticAgent, PlannerAgent, ResearcherAgent, WriterAgent
from .corpus import Document, load_corpus
from .llm import LLM, ScriptedLLM, UsageTracker
from .retrieval import BM25Retriever
from .state import Blackboard, TraceLog


@dataclass
class Guardrails:
    max_steps: int = 30          # agent invocations per run
    max_revisions: int = 2       # writer revisions after the first draft
    max_research_retries: int = 1
    timeout_s: float = 60.0      # wall-clock budget for the whole run
    max_total_tokens: int = 200_000


class GuardrailTripped(RuntimeError):
    pass


@dataclass
class RunResult:
    board: Blackboard
    trace: TraceLog
    usage: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def report(self) -> str:
        return self.board.final_report

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.board.question,
            "status": self.board.status,
            "stop_reason": self.board.stop_reason,
            "report_markdown": self.board.final_report,
            "sub_questions": self.board.sub_questions,
            "metrics": self.metrics,
            "usage": self.usage,
            "trace": self.trace.events,
        }


class Orchestrator:
    def __init__(self, llm: LLM | None = None, docs: list[Document] | None = None,
                 guardrails: Guardrails | None = None, top_k: int = 3, max_subquestions: int = 4):
        self.llm = llm or ScriptedLLM()
        self.docs = docs or load_corpus()
        self.retriever = BM25Retriever(self.docs)
        self.guardrails = guardrails or Guardrails()
        self.planner = PlannerAgent(self.llm, max_subquestions=max_subquestions)
        self.researcher = ResearcherAgent(self.llm, self.retriever, top_k=top_k)
        self.writer = WriterAgent(self.llm)
        self.critic = CriticAgent()

    # ------------------------------------------------------------------ #
    def run(self, question: str) -> RunResult:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        board, trace, usage = Blackboard(question), TraceLog(), UsageTracker()
        self._steps, self._deadline = 0, time.monotonic() + self.guardrails.timeout_s
        trace.log("orchestrator", "start", question=question, llm=self.llm.model,
                  guardrails=self.guardrails.__dict__.copy())
        try:
            self._step(trace, usage, "planner", lambda: self.planner.run(board), self.planner,
                       summarize=lambda subs: {"sub_questions": subs})
            for i in range(len(board.sub_questions)):
                self._research(board, trace, usage, i)

            draft = self._step(trace, usage, "writer", lambda: self.writer.run(board), self.writer,
                               summarize=lambda r: {"revision": 0, "chars": len(r)})
            retries, revisions = 0, 0
            while True:
                crit = self._step(trace, usage, "critic", lambda: self.critic.review(board, draft), None,
                                  summarize=lambda c: {"passed": c.passed, "claims": len(c.claims),
                                                       "flagged": len(c.flagged), "gaps": c.gaps,
                                                       "citation_coverage": round(c.citation_coverage, 3)})
                if crit.passed:
                    break
                if crit.gaps and retries < self.guardrails.max_research_retries:
                    retries += 1
                    for i in crit.gaps:
                        self._research(board, trace, usage, i, top_k=self.researcher.top_k * 2,
                                       query_suffix=board.question, retry=True)
                elif not crit.flagged:
                    trace.log("orchestrator", "accepted_with_gaps", gaps=crit.gaps)
                    break
                if revisions >= self.guardrails.max_revisions:
                    trace.log("orchestrator", "max_revisions_reached", revisions=revisions)
                    break
                revisions += 1
                draft = self._step(trace, usage, "writer", lambda: self.writer.run(board, crit.flagged),
                                   self.writer, summarize=lambda r: {"revision": revisions, "chars": len(r),
                                                                     "fixing": len(crit.flagged)})
            board.final_report = draft
            board.status = "completed"
        except GuardrailTripped as exc:
            board.status, board.stop_reason = "stopped_by_guardrail", str(exc)
            board.final_report = board.drafts[-1] if board.drafts else ""
            trace.log("orchestrator", "guardrail_tripped", reason=str(exc))
        result = RunResult(board, trace, usage.summary())
        result.metrics = run_metrics(board, self._steps)
        trace.log("orchestrator", "finish", status=board.status, **result.metrics)
        return result

    # ------------------------------------------------------------------ #
    def _research(self, board, trace, usage, i, top_k=None, query_suffix="", retry=False):
        return self._step(trace, usage, "researcher", lambda: self.researcher.run(board, i, top_k, query_suffix),
                          self.researcher, summarize=lambda ev: {
                              "sub_question_index": i, "retry": retry, "retrieved": board.retrieved[i],
                              "evidence": [e.evidence_id + ":" + e.source_id for e in ev]})

    def _step(self, trace, usage, agent_name, fn, agent, summarize):
        g = self.guardrails
        if self._steps >= g.max_steps:
            raise GuardrailTripped(f"max_steps={g.max_steps} reached")
        if time.monotonic() > self._deadline:
            raise GuardrailTripped(f"timeout of {g.timeout_s}s exceeded")
        if usage.total_tokens > g.max_total_tokens:
            raise GuardrailTripped(f"token budget {g.max_total_tokens} exceeded")
        self._steps += 1
        t0 = time.perf_counter()
        if agent is not None:
            agent.last_response = None
        out = fn()
        details = summarize(out)
        if agent is not None and agent.last_response is not None:
            u = usage.record(agent_name, agent.last_response)
            details.update(input_tokens=u["input_tokens"], output_tokens=u["output_tokens"])
        trace.log(agent_name, "run", duration_ms=round((time.perf_counter() - t0) * 1000, 2), **details)
        return out


def run_metrics(board: Blackboard, steps: int) -> dict[str, Any]:
    first = board.critiques[0] if board.critiques else None
    last = board.critiques[-1] if board.critiques else None
    return {
        "steps": steps,
        "revisions": max(0, len(board.drafts) - 1),
        "evidence_items": len(board.evidence),
        "sources_cited": len(board.cited_sources()),
        "first_draft_citation_coverage": round(first.citation_coverage, 4) if first else None,
        "first_draft_unsupported_rate": round(first.unsupported_rate, 4) if first else None,
        "final_citation_coverage": round(last.citation_coverage, 4) if last else None,
        "final_unsupported_rate": round(last.unsupported_rate, 4) if last else None,
        "final_claims": len(last.claims) if last else 0,
    }
