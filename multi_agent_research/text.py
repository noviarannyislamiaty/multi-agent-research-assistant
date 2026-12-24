"""Small text utilities shared by retrieval, agents and the critic."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been by can could do does for from has have how in
    into is it its of on or per than that the their them these this those to was
    were what when where which while who why will with within would about over
    more most main any all also our your there they we you not no up out
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = [_stem(t) for t in _TOKEN_RE.findall(text.lower())]
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


def _stem(tok: str) -> str:
    """Very light suffix stripping so 'subscriptions' matches 'subscription'."""
    if tok.isdigit() or len(tok) <= 4:
        return tok
    for suf in ("ies", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) used by the cost stub."""
    return max(1, (len(text) + 3) // 4) if text else 0
