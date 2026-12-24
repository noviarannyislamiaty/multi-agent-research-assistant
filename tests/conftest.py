import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from multi_agent_research.corpus import load_corpus  # noqa: E402


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    # Tests must never reach the network: force the offline scripted LLM.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(scope="session")
def docs():
    return load_corpus(ROOT / "corpus")
