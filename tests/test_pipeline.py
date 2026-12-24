import json

import pytest
from fastapi.testclient import TestClient

from multi_agent_research.api import app
from multi_agent_research.cli import main
from multi_agent_research.evaluation import evaluate, load_questions, recall_at_k
from multi_agent_research.llm import LLMResponse, ScriptedLLM
from multi_agent_research.orchestrator import Guardrails, Orchestrator

Q = "How big is the Veloria e-cargo bike market, who are the competitors, and what are the main risks?"


def test_full_run_completes_with_revision_loop(docs):
    res = Orchestrator(ScriptedLLM(), docs).run(Q)
    b = res.board
    assert b.status == "completed"
    assert len(b.sub_questions) == 3
    assert len(b.drafts) == 2  # first draft had injected errors -> one revision
    assert not b.critiques[0].passed and b.critiques[0].flagged
    assert b.critiques[-1].passed
    assert res.metrics["final_citation_coverage"] == 1.0
    assert res.metrics["final_unsupported_rate"] == 0.0
    assert "## Sources" in res.report and "[B03]" in res.report


def test_clean_writer_passes_first_time(docs):
    res = Orchestrator(ScriptedLLM(inject_draft_errors=False), docs).run(Q)
    assert res.metrics["revisions"] == 0 and res.board.critiques[0].passed


def test_trace_is_json_with_every_agent(docs):
    res = Orchestrator(ScriptedLLM(), docs).run(Q)
    events = json.loads(res.trace.to_json())
    agents = {e["agent"] for e in events}
    assert {"orchestrator", "planner", "researcher", "writer", "critic"} <= agents
    assert [e["step"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["action"] == "finish"
    assert res.usage["llm_calls"] == sum(1 for e in events if e["agent"] in ("planner", "researcher", "writer"))


def test_max_revisions_caps_loop_when_writer_never_fixes(docs):
    class StubbornLLM(ScriptedLLM):
        def complete(self, request):
            resp = super().complete(request)
            if request.role == "writer":
                return LLMResponse(resp.text + "\nUncited speculation that the market will explode.\n", 1, 1, self.model)
            return resp
    res = Orchestrator(StubbornLLM(), docs, Guardrails(max_revisions=2)).run(Q)
    assert res.board.status == "completed"
    assert len(res.board.drafts) == 3
    assert any(e["action"] == "max_revisions_reached" for e in res.trace.events)
    assert res.metrics["final_unsupported_rate"] > 0  # honestly reported, not hidden


def test_max_steps_guardrail(docs):
    res = Orchestrator(ScriptedLLM(), docs, Guardrails(max_steps=3)).run(Q)
    assert res.board.status == "stopped_by_guardrail"
    assert "max_steps" in res.board.stop_reason
    assert res.metrics["steps"] == 3


def test_timeout_guardrail(docs):
    res = Orchestrator(ScriptedLLM(), docs, Guardrails(timeout_s=0.0)).run(Q)
    assert res.board.status == "stopped_by_guardrail" and "timeout" in res.board.stop_reason


def test_token_budget_guardrail(docs):
    res = Orchestrator(ScriptedLLM(), docs, Guardrails(max_total_tokens=100)).run(Q)
    assert res.board.status == "stopped_by_guardrail" and "token budget" in res.board.stop_reason


def test_gap_triggers_research_retry(docs):
    class GapPlanner(ScriptedLLM):
        def complete(self, request):
            if request.role == "planner":
                return LLMResponse(json.dumps({"sub_questions": ["zzz qqq?"]}), 1, 1, self.model)
            return super().complete(request)
    res = Orchestrator(GapPlanner(inject_draft_errors=False), docs).run("What about theft insurance?")
    retries = [e for e in res.trace.events if e["agent"] == "researcher" and e.get("retry")]
    assert len(retries) == 1  # one wider re-search using the original question
    assert res.board.evidence and res.board.status == "completed"


def test_empty_question_rejected(docs):
    with pytest.raises(ValueError):
        Orchestrator(ScriptedLLM(), docs).run("   ")


def test_runs_are_deterministic(docs):
    a = Orchestrator(ScriptedLLM(), docs).run(Q).report
    b = Orchestrator(ScriptedLLM(), docs).run(Q).report
    assert a == b


def test_recall_at_k():
    assert recall_at_k(["B01", "B02"], ["B01", "B15"]) == 0.5
    assert recall_at_k([], []) == 0.0


def test_evaluation_meets_quality_bar(docs):
    res = evaluate(Orchestrator(ScriptedLLM(), docs), load_questions())
    s = res["summary"]
    assert s["n_questions"] == 10 and s["completed"] == 10
    assert s["mean_citation_coverage"] == 1.0
    assert s["mean_unsupported_rate"] == 0.0
    assert s["mean_first_draft_unsupported_rate"] > 0
    assert s["mean_recall_at_k"] >= 0.9


def test_api_research_endpoint():
    client = TestClient(app)
    assert client.get("/health").json()["documents"] == 15
    r = client.post("/research", json={"question": "What are the main risks for the market?", "include_trace": False})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "completed" and "trace" not in body
    assert body["report_markdown"].startswith("# Briefing:")
    assert body["usage"]["cost_usd"] == 0.0


def test_api_validates_input():
    client = TestClient(app)
    assert client.post("/research", json={"question": "hi"}).status_code == 422
    assert client.post("/research", json={"question": "valid question?", "top_k": 50}).status_code == 422


def test_cli_ask_writes_outputs(tmp_path, capsys):
    assert main(["ask", "What financing and leasing options exist?", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "report.md").read_text().startswith("# Briefing:")
    assert json.loads((tmp_path / "trace.json").read_text())[0]["action"] == "start"
    assert json.loads((tmp_path / "result.json").read_text())["status"] == "completed"
