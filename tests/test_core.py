import json

import pytest

from multi_agent_research.corpus import parse_document
from multi_agent_research.llm import (AnthropicLLM, LLMError, LLMRequest, ScriptedLLM, UsageTracker,
                                      LLMResponse, make_llm)
from multi_agent_research.retrieval import BM25Retriever
from multi_agent_research.text import split_sentences, tokenize


def test_corpus_has_15_unique_docs(docs):
    assert len(docs) == 15
    assert len({d.doc_id for d in docs}) == 15
    assert all(d.title and d.text for d in docs)


def test_parse_document_rejects_missing_header():
    with pytest.raises(ValueError):
        parse_document("no header here")
    with pytest.raises(ValueError):
        parse_document("title: x\n---\nbody")  # missing id


def test_tokenize_stems_plurals_and_drops_stopwords():
    toks = tokenize("The subscriptions and the policies of competitors")
    assert toks == ["subscription", "policy", "competitor"]


def test_split_sentences():
    assert split_sentences("One sentence. Two sentence! 3 more.") == ["One sentence.", "Two sentence!", "3 more."]


@pytest.mark.parametrize("query,expected", [
    ("market share of competitors Kestrel Haul", "B03"),
    ("battery range swappable packs", "B06"),
    ("theft insurance claims premiums", "B12"),
    ("import duties lead times assembly plant", "B10"),
])
def test_bm25_ranks_the_right_brief_first(docs, query, expected):
    assert BM25Retriever(docs).search(query, k=3)[0].doc.doc_id == expected


def test_bm25_returns_nothing_for_unknown_terms(docs):
    assert BM25Retriever(docs).search("quantum blockchain zebra", k=3) == []


def test_scripted_planner_decomposes_multi_part_question():
    llm = ScriptedLLM()
    out = llm.complete(LLMRequest("planner", "", "", {"question": "What are pricing and the main risks?"}))
    subs = json.loads(out.text)["sub_questions"]
    assert len(subs) == 2
    assert any("price" in s.lower() for s in subs) and any("risk" in s.lower() for s in subs)


def test_scripted_planner_falls_back_for_vague_question():
    out = ScriptedLLM().complete(LLMRequest("planner", "", "", {"question": "Tell me everything"}))
    assert len(json.loads(out.text)["sub_questions"]) == 3


def test_scripted_llm_rejects_unknown_role():
    with pytest.raises(LLMError):
        ScriptedLLM().complete(LLMRequest("poet", "", "", {}))


def test_usage_tracker_costs():
    t = UsageTracker()
    t.record("writer", LLMResponse("x", 1_000_000, 100_000, "claude-sonnet-5-5"))
    t.record("planner", LLMResponse("x", 500, 500, "scripted"))
    s = t.summary()
    assert s["llm_calls"] == 2
    assert s["cost_usd"] == pytest.approx(2.0 + 1.0)  # $2/M in + $10/M out
    assert s["by_agent"]["planner"]["cost_usd"] == 0.0
    assert s["reference_cost_usd"] > s["cost_usd"]  # scripted tokens priced as Claude


def test_make_llm_uses_scripted_without_key():
    assert isinstance(make_llm("auto"), ScriptedLLM)
    with pytest.raises(LLMError):
        AnthropicLLM()  # no key -> refuses to construct, never calls the network
    with pytest.raises(ValueError):
        make_llm("gpt")
