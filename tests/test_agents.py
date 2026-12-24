import json

from multi_agent_research.agents import CriticAgent, PlannerAgent, ResearcherAgent, WriterAgent
from multi_agent_research.llm import LLMResponse, ScriptedLLM
from multi_agent_research.retrieval import BM25Retriever
from multi_agent_research.state import Blackboard, Evidence


class FixedLLM:
    """Fake LLM returning canned text, to test agents' parsing/validation paths."""
    model = "scripted"

    def __init__(self, text):
        self.text = text

    def complete(self, request):
        return LLMResponse(self.text, 10, 10, self.model)


def _board_with_evidence():
    b = Blackboard("What do bikes cost?", sub_questions=["What do bikes cost?"])
    b.evidence = [Evidence("E1.1", 0, "B02", "Pricing", "The average retail price of a two-wheel e-cargo bike in "
                           "Veloria is 3,200 crowns, while three-wheel models average 4,900 crowns.", 1.0)]
    return b


def test_planner_accepts_fenced_json_and_dedupes():
    llm = FixedLLM('```json\n{"sub_questions": ["A?", "A?", "B?"]}\n```')
    b = Blackboard("q")
    assert PlannerAgent(llm).run(b) == ["A?", "B?"]


def test_planner_falls_back_to_question_on_bad_json():
    b = Blackboard("What is the outlook?")
    assert PlannerAgent(FixedLLM("not json")).run(b) == ["What is the outlook?"]


def test_researcher_drops_hallucinated_or_unretrieved_quotes(docs):
    fake = FixedLLM(json.dumps({"evidence": [
        {"source_id": "B03", "quote": "Kestrel Haul holds roughly 31 percent market share and focuses on three-wheel fleet models."},
        {"source_id": "B03", "quote": "Kestrel Haul holds 90 percent of the market."},  # not in the text
        {"source_id": "B99", "quote": "Unknown source."},
        {"source_id": "B06", "quote": "Cold winters in the northern provinces cut usable range by up to 25 percent."},
    ]}))
    b = Blackboard("q", sub_questions=["Who are the competitors and their market share?"])
    ev = ResearcherAgent(fake, BM25Retriever(docs), top_k=1).run(b, 0)
    assert [e.source_id for e in ev] == ["B03"]  # B06 is real but was not retrieved
    assert b.retrieved[0] == ["B03"]


def test_scripted_researcher_extracts_verbatim_evidence(docs):
    b = Blackboard("q", sub_questions=["What financing and leasing options exist?"])
    ev = ResearcherAgent(ScriptedLLM(), BM25Retriever(docs)).run(b, 0)
    assert ev and ev[0].source_id == "B11"
    texts = {d.doc_id: d.text for d in docs}
    assert all(e.quote in texts[e.source_id] for e in ev)


def test_writer_appends_numbered_sources_and_strips_model_sources():
    b = _board_with_evidence()
    report = WriterAgent(FixedLLM("# Briefing\n\nPrice is 3,200 crowns [1].\n\n## Sources\n1. made up")).run(b)
    assert "made up" not in report
    assert report.rstrip().endswith("1. [B02] Pricing")
    assert len(b.drafts) == 1


def test_critic_flags_uncited_and_out_of_range_citations():
    b = _board_with_evidence()
    report = ("# B\n\n## S\n\nThe average retail price of a two-wheel e-cargo bike in Veloria is 3,200 crowns [1]. "
              "Prices will triple next year for every buyer. Three-wheel models average 4,900 crowns [7].\n\n## Sources\n\n1. [B02] Pricing\n")
    c = CriticAgent().review(b, report)
    reasons = [x.reason for x in c.flagged]
    assert len(c.claims) == 3 and not c.passed
    assert "no citation" in reasons and "citation number not in source list" in reasons
    assert c.citation_coverage == 2 / 3


def test_critic_flags_citation_that_does_not_support_claim():
    b = _board_with_evidence()
    c = CriticAgent().review(b, "## S\n\nInsurers grant discounts of up to 15 percent for GPS trackers [1].\n")
    assert c.flagged and c.flagged[0].reason.startswith("low overlap")


def test_critic_handles_citation_after_full_stop_and_ignores_headings_and_quotes():
    b = _board_with_evidence()
    report = ("# Briefing: anything goes here\n\n> Evidence gap: nothing.\n\n"
              "The average retail price of a two-wheel e-cargo bike in Veloria is 3,200 crowns. [1]\n")
    c = CriticAgent().review(b, report)
    assert len(c.claims) == 1 and c.passed


def test_critic_reports_gaps_for_subquestions_without_evidence():
    b = _board_with_evidence()
    b.sub_questions.append("What about the weather?")
    c = CriticAgent().review(b, "The average retail price of a two-wheel e-cargo bike in Veloria is 3,200 crowns [1].")
    assert c.gaps == [1] and not c.passed
