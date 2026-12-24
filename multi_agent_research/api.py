"""FastAPI service exposing POST /research."""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .corpus import Document, load_corpus
from .llm import make_llm
from .orchestrator import Guardrails, Orchestrator

app = FastAPI(title="Multi-Agent Research & Report Writer", version="0.1.0")


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=500)
    top_k: int = Field(3, ge=1, le=10)
    max_revisions: int = Field(2, ge=0, le=5)
    include_trace: bool = True


@lru_cache(maxsize=1)
def _corpus() -> tuple[Document, ...]:
    return tuple(load_corpus())


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(_corpus())}


@app.post("/research")
def research(req: ResearchRequest) -> dict:
    question = req.question.strip()
    if len(question) < 5:
        raise HTTPException(status_code=422, detail="question is too short")
    # "auto": Claude when ANTHROPIC_API_KEY is set, otherwise the offline scripted LLM.
    orch = Orchestrator(make_llm("auto"), list(_corpus()),
                        Guardrails(max_revisions=req.max_revisions, timeout_s=120.0), top_k=req.top_k)
    out = orch.run(question).to_dict()
    if not req.include_trace:
        out.pop("trace")
    return out
