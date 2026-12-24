"""Loads the local document corpus (no web access, by design)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    path: str = ""


def parse_document(raw: str, path: str = "") -> Document:
    header, sep, body = raw.partition("\n---\n")
    if not sep:
        raise ValueError(f"document {path!r} has no '---' header separator")
    meta: dict[str, str] = {}
    for line in header.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    if "id" not in meta or "title" not in meta:
        raise ValueError(f"document {path!r} needs 'id' and 'title' fields")
    return Document(meta["id"], meta["title"], body.strip(), path)


def load_corpus(directory: str | Path = DEFAULT_CORPUS_DIR) -> list[Document]:
    directory = Path(directory)
    docs = [parse_document(p.read_text(encoding="utf-8"), str(p)) for p in sorted(directory.glob("*.md"))]
    if not docs:
        raise FileNotFoundError(f"no .md documents found in {directory}")
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate document ids in corpus")
    return docs
