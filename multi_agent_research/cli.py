"""Command-line interface: ask | evaluate | serve."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import DEFAULT_CORPUS_DIR, load_corpus
from .evaluation import DEFAULT_QUESTIONS, evaluate, load_questions
from .llm import make_llm
from .orchestrator import Guardrails, Orchestrator


def build_orchestrator(args: argparse.Namespace) -> Orchestrator:
    llm = make_llm(args.llm, inject_draft_errors=not args.no_draft_errors)
    guard = Guardrails(max_steps=args.max_steps, max_revisions=args.max_revisions, timeout_s=args.timeout)
    return Orchestrator(llm, load_corpus(args.corpus), guard, top_k=args.top_k)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mara", description="Multi-Agent Research & Report Writer")
    p.add_argument("--llm", choices=["auto", "scripted", "anthropic"], default="scripted",
                   help="scripted (offline, default), anthropic (needs ANTHROPIC_API_KEY) or auto")
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS_DIR))
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--max-revisions", type=int, default=2)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--no-draft-errors", action="store_true",
                   help="scripted LLM: do not inject errors into the first draft")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="research a question and write a cited briefing")
    a.add_argument("question")
    a.add_argument("--out", default="reports", help="directory for report.md, trace.json, result.json")

    e = sub.add_parser("evaluate", help="run the labeled question set and print metrics")
    e.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    e.add_argument("--out", default="reports/eval_results.json")

    s = sub.add_parser("serve", help="start the FastAPI server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn  # optional dependency
        uvicorn.run("multi_agent_research.api:app", host=args.host, port=args.port)
        return 0

    orch = build_orchestrator(args)
    if args.cmd == "ask":
        res = orch.run(args.question)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(res.report, encoding="utf-8")
        res.trace.save(out / "trace.json")
        (out / "result.json").write_text(json.dumps(res.to_dict(), indent=2, default=str), encoding="utf-8")
        print(res.report)
        print(json.dumps({"status": res.board.status, **res.metrics, "usage": {
            k: res.usage[k] for k in ("llm_calls", "total_tokens", "cost_usd", "reference_cost_usd")}}, indent=2),
            file=sys.stderr)
        return 0 if res.board.status == "completed" else 2

    results = evaluate(orch, load_questions(args.questions))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["summary"], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
