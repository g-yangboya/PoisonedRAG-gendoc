"""Streaming BEIR JSONL access backed by a small SQLite document store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable


def iter_corpus(path: Path) -> Iterable[tuple[str, str, str]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row.get("_id", row.get("id", ""))).strip()
            text = str(row.get("text", "")).strip()
            title = str(row.get("title", "")).strip()
            if not doc_id:
                raise ValueError(f"invalid BEIR corpus row {line_number}: missing doc ID")
            if not (title or text):
                continue
            yield doc_id, title, text


def load_target_queries(path: Path, target_ids: set[str]) -> dict[str, str]:
    found = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = str(row.get("_id", row.get("id", ""))).strip()
            if query_id in target_ids:
                text = str(row.get("text", row.get("question", ""))).strip()
                if not text:
                    raise ValueError(f"empty BEIR query at row {line_number}")
                found[query_id] = text
    missing = target_ids - set(found)
    if missing:
        raise ValueError(f"BEIR queries missing {len(missing)} target IDs")
    return found


class CorpusStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.connection = sqlite3.connect(str(self.path))

    @classmethod
    def create(cls, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        store = cls(path)
        store.connection.execute(
            "CREATE TABLE IF NOT EXISTS documents "
            "(position INTEGER PRIMARY KEY, doc_id TEXT UNIQUE, title TEXT, text TEXT)"
        )
        return store

    def add_many(self, rows):
        self.connection.executemany(
            "INSERT INTO documents(position, doc_id, title, text) VALUES (?, ?, ?, ?)",
            rows,
        )
        self.connection.commit()

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def documents(self, positions: list[int]) -> list[dict]:
        result = []
        for position in positions:
            row = self.connection.execute(
                "SELECT doc_id, title, text FROM documents WHERE position=?", (int(position),)
            ).fetchone()
            if row is None:
                raise ValueError(f"corpus position {position} missing from SQLite store")
            doc_id, title, text = row
            result.append({
                "doc_id": doc_id,
                "text": f"{title}\n{text}" if title else text,
            })
        return result

    def close(self):
        self.connection.close()

