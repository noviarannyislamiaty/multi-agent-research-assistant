"""Multi-Agent Research & Report Writer.

Planner -> Researchers -> Writer <-> Critic, coordinated by an orchestrator
over a shared blackboard. Runs fully offline with a deterministic scripted
LLM; optionally uses the Anthropic Claude API when ANTHROPIC_API_KEY is set.
"""

__version__ = "0.1.0"
