"""SQLite persistence for documents, chunks, vectors, users and the audit log."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

import numpy as np

from .models import Chunk, Principal
from .security import hash_password, verify_password

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY, title TEXT, source TEXT UNIQUE, roles TEXT, classification INTEGER);
CREATE TABLE IF NOT EXISTS chunks(
  id TEXT PRIMARY KEY, doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
  position INTEGER, text TEXT, vector BLOB);
CREATE TABLE IF NOT EXISTS users(
  username TEXT PRIMARY KEY, password TEXT, roles TEXT, clearance INTEGER);
CREATE TABLE IF NOT EXISTS audit(
  ts REAL, username TEXT, action TEXT, detail TEXT);
"""


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()

    # ---- metadata ----
    def version(self) -> int:
        return int(self.get_meta("version") or 0)

    def get_meta(self, key: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, value))

    # ---- documents ----
    def upsert_document(self, doc_id, title, source, roles, classification, chunks, vectors):
        with self.lock, self.db:
            self.db.execute("DELETE FROM documents WHERE source=? OR id=?", (source, doc_id))
            self.db.execute("INSERT INTO documents VALUES(?,?,?,?,?)",
                            (doc_id, title, source, json.dumps(sorted(roles)), classification))
            self.db.executemany(
                "INSERT INTO chunks VALUES(?,?,?,?,?)",
                [(f"{doc_id}:{i}", doc_id, i, text, np.asarray(vec, np.float32).tobytes())
                 for i, (text, vec) in enumerate(zip(chunks, vectors))])
            self.set_meta("version", str(self.version() + 1))

    def delete_document(self, doc_id: str) -> bool:
        with self.lock, self.db:
            found = self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount > 0
            if found:
                self.set_meta("version", str(self.version() + 1))
        return found

    def list_documents(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id,title,source,roles,classification FROM documents ORDER BY title").fetchall()
        return [{"id": r[0], "title": r[1], "source": r[2], "roles": json.loads(r[3]),
                 "classification": r[4]} for r in rows]

    def all_chunks(self) -> tuple[list[Chunk], np.ndarray]:
        with self.lock:
            rows = self.db.execute(
                "SELECT c.id,c.doc_id,d.title,d.source,c.text,c.position,d.roles,"
                "d.classification,c.vector FROM chunks c JOIN documents d ON d.id=c.doc_id "
                "ORDER BY c.doc_id,c.position").fetchall()
        chunks = [Chunk(r[0], r[1], r[2], r[3], r[4], r[5], frozenset(json.loads(r[6])), r[7])
                  for r in rows]
        vectors = (np.stack([np.frombuffer(r[8], np.float32) for r in rows])
                   if rows else np.zeros((0, 0), np.float32))
        return chunks, vectors

    # ---- users ----
    def add_user(self, username: str, password: str, roles: list[str], clearance: int) -> None:
        if len(password) < 8:
            raise ValueError("password must be at least 8 characters")
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO users VALUES(?,?,?,?)",
                            (username, hash_password(password), json.dumps(sorted(set(roles))),
                             clearance))

    def get_principal(self, username: str) -> Principal | None:
        with self.lock:
            row = self.db.execute("SELECT roles,clearance FROM users WHERE username=?",
                                  (username,)).fetchone()
        return Principal(username, frozenset(json.loads(row[0])), row[1]) if row else None

    def authenticate(self, username: str, password: str) -> Principal | None:
        with self.lock:
            row = self.db.execute("SELECT password FROM users WHERE username=?",
                                  (username,)).fetchone()
        if row and verify_password(password, row[0]):
            return self.get_principal(username)
        return None

    # ---- audit ----
    def audit(self, username: str, action: str, detail: dict) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT INTO audit VALUES(?,?,?,?)",
                            (time.time(), username, action, json.dumps(detail)))

    def audit_log(self, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM audit ORDER BY ts DESC LIMIT ?",
                                   (limit,)).fetchall()
        return [{"ts": r[0], "username": r[1], "action": r[2], "detail": json.loads(r[3])}
                for r in rows]
