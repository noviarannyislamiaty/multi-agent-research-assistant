# Architecture notes

## Components

| Component | File | Uses an LLM? | Responsibility |
|---|---|---|---|
| Orchestrator | `orchestrator.py` | no | Runs the graph, enforces guardrails, logs every step, aggregates usage |
| Blackboard | `state.py` | no | Single shared state: question, sub-questions, retrievals, evidence, drafts, critiques |
| TraceLog | `state.py` | no | Append-only JSON step log (agent, action, duration, tokens, decisions) |
| Planner | `agents.py` | yes | Question -> 2-4 sub-questions (JSON) |
| Researcher | `agents.py` | yes (extraction) | BM25 top-k over the local corpus, then verbatim evidence extraction (JSON); quotes that are not exact spans of a retrieved brief are dropped |
| Writer | `agents.py` | yes | Markdown briefing with `[n]` citations; the numbered Sources list is appended by code, not by the model |
| Critic | `agents.py` | no (rule-based) | Splits the report into claims, checks every claim has a valid citation and that its words are supported by the cited evidence; reports evidence gaps |
| UsageTracker | `llm.py` | no | Token and cost accounting per agent (actual cost + "what this would cost on Claude Sonnet 5.5") |

## Control flow

```
start
  -> planner
  -> researcher x N (one per sub-question)
  -> writer (draft 0)
  -> critic --passed--------------------------------------------> finish
        |--gaps & retries left--> researcher(wider k, + original question) -> writer -> critic
        |--flagged & revisions left--> writer(revise with flagged claims) -> critic
        |--only gaps, no retries left--> finish (accepted_with_gaps, gap noted in report)
        '--revisions exhausted--> finish (max_revisions_reached; metrics show remaining issues)
Before every step: max_steps, wall-clock timeout and token budget are checked;
tripping one stops the run with status "stopped_by_guardrail" and returns the latest draft.
```

## Mapping to LangGraph (not a dependency)

The orchestrator is ~150 lines of plain Python so it is easy to read and test.
The same design maps one-to-one onto LangGraph if a client already uses it:

| This project | LangGraph |
|---|---|
| `Blackboard` dataclass | `StateGraph(State)` typed state |
| `PlannerAgent.run`, `ResearcherAgent.run`, `WriterAgent.run`, `CriticAgent.review` | nodes (`graph.add_node("planner", plan_fn)`) |
| the `while` loop after the critic | `graph.add_conditional_edges("critic", route)` returning `"writer"`, `"researcher"` or `END` |
| `Guardrails.max_steps` | `recursion_limit` in the run config |
| `TraceLog` | LangGraph checkpointer / LangSmith traces |

A sketch:

```python
g = StateGraph(State)
g.add_node("planner", plan); g.add_node("research", research_all)
g.add_node("write", write); g.add_node("critic", critique)
g.add_edge(START, "planner"); g.add_edge("planner", "research")
g.add_edge("research", "write"); g.add_edge("write", "critic")
g.add_conditional_edges("critic", route, {"revise": "write", "research": "research", "done": END})
app = g.compile()
app.invoke({"question": q}, {"recursion_limit": 30})
```
