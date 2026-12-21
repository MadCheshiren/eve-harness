"""Conflict-free Cachalot SQLite sync, safetensors-only LoRA validation, secret guard, and .evepack hopping."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import struct
import time
import zlib
from pathlib import Path
from typing import Any

from .wire import encode_frame, pack_tokens

# Deterministic secret patterns blocked before any memory write or mesh sync
SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
]


def detect_secret(text: str) -> str | None:
    """Returns matched pattern description if text looks like a secret, else None."""
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            return pat.pattern[:32]
    return None


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# SafeTensors-Only Skill Validator (Rejects .pt / .pkl Pickles Outright)
# ---------------------------------------------------------------------------
def validate_safetensors_lora(filename: str, raw: bytes, expected_base_sha256: str | None = None) -> tuple[bool, str, dict]:
    ext = Path(filename).suffix.lower()
    if ext != ".safetensors":
        return False, f"rejected_non_safetensors:{ext}", {}
    if len(raw) < 10:
        return False, "truncated_safetensors", {}
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    if hdr_len == 0 or hdr_len > 10_000_000 or 8 + hdr_len > len(raw):
        return False, "corrupt_safetensors_header", {}
    try:
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    except Exception:
        return False, "invalid_safetensors_json", {}
    if not isinstance(hdr, dict):
        return False, "invalid_safetensors_schema", {}
    meta = hdr.get("__metadata__", {})
    if expected_base_sha256 and isinstance(meta, dict):
        pinned = meta.get("base_sha256")
        if pinned and pinned != expected_base_sha256:
            return False, f"base_hash_mismatch:{pinned[:8]}", {}
    return True, "ok", meta if isinstance(meta, dict) else {}


def make_minimal_safetensors(tensors_meta: dict[str, str], payload: bytes = b"\x00" * 16) -> bytes:
    """Helper to build a valid minimal .safetensors binary for tests and skill packaging."""
    hdr = {
        "__metadata__": tensors_meta,
        "lora_a": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, len(payload)]},
    }
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + payload


# ---------------------------------------------------------------------------
# Local-First SQLite WAL Store (Cachalot-Compatible Revision & Conflict Sync)
# ---------------------------------------------------------------------------
class LocalMemoryStore:
    """Minimal SQLite WAL store supporting revision tracking, conflict flagging, and staged_writes."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                scope TEXT NOT NULL,
                subject_key TEXT NOT NULL,
                revision INTEGER NOT NULL,
                parent_hash TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                body TEXT NOT NULL,
                actor TEXT NOT NULL,
                updated_ts REAL NOT NULL,
                PRIMARY KEY (scope, subject_key)
            );
            CREATE TABLE IF NOT EXISTS staged_writes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                subject_key TEXT NOT NULL,
                status TEXT NOT NULL,
                actor TEXT NOT NULL,
                body TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS claims (
                task_id TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                attribute TEXT NOT NULL,
                value TEXT NOT NULL,
                unit_or_date TEXT NOT NULL DEFAULT '',
                source_ref TEXT NOT NULL DEFAULT '',
                stance TEXT NOT NULL DEFAULT 'assert',
                created_ts REAL NOT NULL,
                PRIMARY KEY (task_id, entity_key, attribute, value, source_ref)
            );
            CREATE INDEX IF NOT EXISTS idx_claims_task_ea ON claims(task_id, entity_key, attribute);
            CREATE TABLE IF NOT EXISTS dead_ends (
                scope TEXT NOT NULL,
                strategy_hash TEXT NOT NULL,
                summary TEXT NOT NULL,
                score REAL NOT NULL,
                updated_ts REAL NOT NULL,
                PRIMARY KEY (scope, strategy_hash)
            );
            """
        )
        self.conn.commit()

    def close(self):
        self.conn.close()

    def write_memory(self, scope: str, subject_key: str, body: str, actor: str = "user") -> tuple[bool, str, int]:
        """Writes active memory for actor='user', or stages into staged_writes for small-model proposals."""
        sec = detect_secret(body)
        if sec is not None:
            return False, f"secret_blocked:{sec}", 0
        c_hash = sha256_hex(body.encode("utf-8"))
        now = time.time()

        if actor != "user":
            # Small-model writes ALWAYS land in staged_writes with zero direct authority
            self.conn.execute(
                "INSERT INTO staged_writes(scope, subject_key, status, actor, body, content_hash, reason, created_ts) VALUES(?,?,?,?,?,?,?,?)",
                (scope, subject_key, "proposed", actor, body, c_hash, "small_model_staged", now),
            )
            self.conn.commit()
            return True, "staged", 0

        row = self.conn.execute(
            "SELECT revision, content_hash FROM memories WHERE scope=? AND subject_key=?",
            (scope, subject_key),
        ).fetchone()
        if row is None:
            rev, parent = 1, ""
        else:
            rev, parent = row[0] + 1, row[1]
        self.conn.execute(
            """
            INSERT INTO memories(scope, subject_key, revision, parent_hash, content_hash, body, actor, updated_ts)
            VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(scope, subject_key) DO UPDATE SET
                revision=excluded.revision,
                parent_hash=excluded.parent_hash,
                content_hash=excluded.content_hash,
                body=excluded.body,
                actor=excluded.actor,
                updated_ts=excluded.updated_ts
            """,
            (scope, subject_key, rev, parent, c_hash, body, actor, now),
        )
        self.conn.commit()
        return True, "committed", rev

    def get_memory(self, scope: str, subject_key: str) -> dict | None:
        r = self.conn.execute(
            "SELECT scope, subject_key, revision, parent_hash, content_hash, body, actor FROM memories WHERE scope=? AND subject_key=?",
            (scope, subject_key),
        ).fetchone()
        if not r:
            return None
        return {
            "scope": r[0],
            "subject_key": r[1],
            "revision": r[2],
            "parent_hash": r[3],
            "content_hash": r[4],
            "body": r[5],
            "actor": r[6],
        }

    def list_staged(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self.conn.execute(
                "SELECT id, scope, subject_key, status, actor, body, content_hash, reason FROM staged_writes WHERE status=?",
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, scope, subject_key, status, actor, body, content_hash, reason FROM staged_writes"
            ).fetchall()
        return [
            {
                "id": r[0], "scope": r[1], "subject_key": r[2], "status": r[3],
                "actor": r[4], "body": r[5], "content_hash": r[6], "reason": r[7],
            }
            for r in rows
        ]

    def head_revision(self) -> int:
        r = self.conn.execute("SELECT COALESCE(MAX(revision), 0) FROM memories").fetchone()
        return int(r[0]) if r else 0

    def export_compact_delta(self, since_rev: int = 0) -> list[list[Any]]:
        """Positional compact tuples (no repeated field names on the wire!)."""
        rows = self.conn.execute(
            "SELECT scope, subject_key, revision, parent_hash, content_hash, body, actor FROM memories WHERE revision > ?",
            (since_rev,),
        ).fetchall()
        return [list(r) for r in rows]

    def apply_compact_delta(self, rows: list[list[Any]]) -> dict[str, int]:
        """Applies remote revisions with strict conflict detection (zero silent overwrites)."""
        applied, conflicts, skipped, blocked = 0, 0, 0, 0
        now = time.time()
        for row in rows:
            scope, skey, r_rev, r_parent, r_hash, body, actor = row
            if detect_secret(body) is not None:
                blocked += 1
                continue
            cur = self.conn.execute(
                "SELECT revision, content_hash, body FROM memories WHERE scope=? AND subject_key=?",
                (scope, skey),
            ).fetchone()
            if cur is None:
                self.conn.execute(
                    "INSERT INTO memories(scope, subject_key, revision, parent_hash, content_hash, body, actor, updated_ts) VALUES(?,?,?,?,?,?,?,?)",
                    (scope, skey, r_rev, r_parent, r_hash, body, actor, now),
                )
                applied += 1
            else:
                l_rev, l_hash, _ = cur
                if l_hash == r_hash:
                    skipped += 1
                elif r_rev > l_rev and r_parent == l_hash:
                    # Clean linear descendant -> fast-forward!
                    self.conn.execute(
                        "UPDATE memories SET revision=?, parent_hash=?, content_hash=?, body=?, actor=?, updated_ts=? WHERE scope=? AND subject_key=?",
                        (r_rev, r_parent, r_hash, body, actor, now, scope, skey),
                    )
                    applied += 1
                else:
                    # Divergent offline edit! Preserve BOTH and explicitly flag conflict in staged_writes.
                    self.conn.execute(
                        "INSERT INTO staged_writes(scope, subject_key, status, actor, body, content_hash, reason, created_ts) VALUES(?,?,?,?,?,?,?,?)",
                        (scope, skey, "conflict", actor, body, r_hash, f"divergent_rev:{l_rev}_vs_{r_rev}", now),
                    )
                    conflicts += 1
        self.conn.commit()
        return {"applied": applied, "conflicts": conflicts, "skipped": skipped, "blocked": blocked}

    # ------------------------------------------------------------------
    # Typed Claim-Pair SQLite Contradiction Detector (arXiv:2611.22245)
    # ------------------------------------------------------------------
    def record_claims(self, task_id: str, claims: list[dict[str, Any]]) -> dict[str, int]:
        """Stores compact typed claims for a shard task while blocking raw secrets."""
        inserted, blocked, skipped = 0, 0, 0
        now = time.time()
        for c in claims:
            ek = str(c.get("entity_key", "")).strip().lower()
            attr = str(c.get("attribute", "")).strip().lower()
            val = str(c.get("value", "")).strip()
            unit = str(c.get("unit_or_date", "")).strip()
            src = str(c.get("source_ref", "")).strip()
            stance = str(c.get("stance", "assert")).strip().lower() or "assert"
            if not (ek and attr and val):
                skipped += 1
                continue
            if detect_secret(f"{ek} {attr} {val} {unit} {src}") is not None:
                blocked += 1
                continue
            self.conn.execute(
                """
                INSERT OR REPLACE INTO claims(task_id, entity_key, attribute, value, unit_or_date, source_ref, stance, created_ts)
                VALUES(?,?,?,?,?,?,?,?)
                """,
                (task_id, ek, attr, val, unit, src, stance, now),
            )
            inserted += 1
        self.conn.commit()
        return {"inserted": inserted, "blocked": blocked, "skipped": skipped}

    def detect_claim_conflicts(self, task_id: str) -> dict[str, Any]:
        """Deterministically isolates conflicting (entity_key, attribute) claim pairs in SQLite (0 ms)."""
        conflict_keys = set(
            self.conn.execute(
                """
                SELECT entity_key, attribute
                FROM claims
                WHERE task_id = ?
                GROUP BY entity_key, attribute
                HAVING COUNT(DISTINCT value) > 1
                ORDER BY entity_key, attribute
                """,
                (task_id,),
            ).fetchall()
        )
        rows = self.conn.execute(
            """
            SELECT entity_key, attribute, value, unit_or_date, source_ref, stance
            FROM claims
            WHERE task_id = ?
            ORDER BY entity_key, attribute, value, source_ref
            """,
            (task_id,),
        ).fetchall()

        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for ek, attr, val, unit, src, stance in rows:
            grouped.setdefault((ek, attr), []).append(
                {"value": val, "unit_or_date": unit, "source_ref": src, "stance": stance}
            )

        conflicts = []
        clean_facts = []
        for (ek, attr), entries in grouped.items():
            if (ek, attr) in conflict_keys:
                conflicts.append({"entity_key": ek, "attribute": attr, "claims": entries})
            else:
                first = entries[0]
                clean_facts.append(
                    {
                        "entity_key": ek,
                        "attribute": attr,
                        "value": first["value"],
                        "unit_or_date": first["unit_or_date"],
                        "sources": [e["source_ref"] for e in entries if e["source_ref"]],
                    }
                )
        return {
            "task_id": task_id,
            "total_claims": len(rows),
            "conflicts": conflicts,
            "clean_facts": clean_facts,
        }

    def clear_task_claims(self, task_id: str) -> None:
        self.conn.execute("DELETE FROM claims WHERE task_id = ?", (task_id,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # TMAS Shared Dead-End Strategy Table (< 1 KB sync across peers)
    # ------------------------------------------------------------------
    @staticmethod
    def strategy_hash(strategy: str) -> str:
        norm = " ".join(strategy.strip().lower().split())
        return sha256_hex(norm.encode("utf-8"))[:12]

    def record_dead_end(self, scope: str, strategy: str, score: float, reason: str = "") -> tuple[bool, str]:
        """Records a failed strategy hash + compact summary (< 80 chars) to prevent repeat search."""
        raw_text = f"{strategy} {reason}".strip()
        sec = detect_secret(raw_text)
        if sec is not None:
            return False, f"secret_blocked:{sec}"
        sh = self.strategy_hash(strategy)
        summary = strategy.strip()[:48]
        if reason:
            summary = f"{summary} ({reason.strip()[:26]})"
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO dead_ends(scope, strategy_hash, summary, score, updated_ts)
            VALUES(?,?,?,?,?)
            ON CONFLICT(scope, strategy_hash) DO UPDATE SET
                summary=excluded.summary,
                score=MIN(dead_ends.score, excluded.score),
                updated_ts=MAX(dead_ends.updated_ts, excluded.updated_ts)
            """,
            (scope, sh, summary[:80], float(score), now),
        )
        self.conn.commit()
        return True, sh

    def has_dead_end(self, scope: str, strategy: str) -> bool:
        sh = self.strategy_hash(strategy)
        r = self.conn.execute(
            "SELECT 1 FROM dead_ends WHERE scope=? AND strategy_hash=?",
            (scope, sh),
        ).fetchone()
        return r is not None

    def list_dead_ends(self, scope: str, limit: int = 8) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT strategy_hash, summary, score, updated_ts FROM dead_ends WHERE scope=? ORDER BY updated_ts DESC LIMIT ?",
            (scope, int(limit)),
        ).fetchall()
        return [
            {"strategy_hash": r[0], "summary": r[1], "score": r[2], "updated_ts": r[3]}
            for r in rows
        ]

    def export_dead_ends_delta(self, since_ts: float = 0.0, limit: int = 24) -> list[list[Any]]:
        """Positional compact tuples keeping cross-peer dead-end sync strictly under 1 KB."""
        rows = self.conn.execute(
            "SELECT scope, strategy_hash, summary, score, updated_ts FROM dead_ends WHERE updated_ts > ? ORDER BY updated_ts DESC LIMIT ?",
            (float(since_ts), int(limit)),
        ).fetchall()
        return [[r[0], r[1], r[2], round(float(r[3]), 4), int(r[4])] for r in rows]

    def apply_dead_ends_delta(self, rows: list[list[Any]]) -> dict[str, int]:
        applied, blocked = 0, 0
        for row in rows:
            scope, sh, summary, score, ts = row
            if detect_secret(str(summary)) is not None:
                blocked += 1
                continue
            self.conn.execute(
                """
                INSERT INTO dead_ends(scope, strategy_hash, summary, score, updated_ts)
                VALUES(?,?,?,?,?)
                ON CONFLICT(scope, strategy_hash) DO UPDATE SET
                    summary=excluded.summary,
                    score=MIN(dead_ends.score, excluded.score),
                    updated_ts=MAX(dead_ends.updated_ts, excluded.updated_ts)
                """,
                (str(scope), str(sh)[:16], str(summary)[:80], float(score), float(ts)),
            )
            applied += 1
        self.conn.commit()
        return {"applied": applied, "blocked": blocked}


# ---------------------------------------------------------------------------
# Content-Addressed Blob Store & Adaptive .evepack Hop Helper
# ---------------------------------------------------------------------------
class BlobStore:
    """Content-addressed local cache for base weights, safetensors LoRAs, and hop states."""

    def __init__(self, root_dir: str):
        self.root = Path(root_dir)
        self.blobs_dir = self.root / "blobs"
        self.loras_dir = self.root / "loras"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.loras_dir.mkdir(parents=True, exist_ok=True)
        self._lora_index: dict[str, str] = {}  # sha256_hex -> filename

    def has_blob(self, digest_hex: str) -> bool:
        return (self.blobs_dir / digest_hex).is_file()

    def put_blob(self, data: bytes, expected_hex: str | None = None) -> str:
        digest = sha256_hex(data)
        if expected_hex and digest != expected_hex:
            raise ValueError(f"Blob SHA-256 mismatch: expected {expected_hex}, got {digest}")
        p = self.blobs_dir / digest
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        return digest

    def get_blob(self, digest_hex: str) -> bytes:
        p = self.blobs_dir / digest_hex
        if not p.is_file():
            raise FileNotFoundError(digest_hex)
        return p.read_bytes()

    def install_lora(self, name: str, raw: bytes, expected_base_sha256: str | None = None) -> tuple[bool, str, str]:
        ok, reason, _ = validate_safetensors_lora(name, raw, expected_base_sha256)
        if not ok:
            return False, reason, ""
        digest = self.put_blob(raw)
        dst = self.loras_dir / Path(name).name
        dst.write_bytes(raw)
        self._lora_index[digest] = Path(name).name
        return True, "ok", digest

    def list_loras(self) -> dict[str, str]:
        return dict(self._lora_index)


def choose_hop_mode(link_mbps: float, target_tier: str, same_backend: bool) -> str:
    """Adaptive raw-tensor vs compressed-text-replay transfer rule."""
    if link_mbps >= 80.0 and target_tier == "phone_cpu" and same_backend:
        return "raw_state"
    return "text_replay"


def build_compact_hop_offer(
    hop_id: str,
    src_peer: str,
    base_sha256_bytes: bytes,
    lora_hashes: list[tuple[str, bytes]],
    delta_bytes: bytes,
    token_ids: list[int],
    transfer_mode: str,
) -> tuple[dict[int, Any], dict[str, bytes]]:
    """Builds a minimal integer-keyed CBOR .evepack manifest + missing blob map.

    Integer key map (1 byte per key in CBOR):
      0: hop_id (str)
      1: src_peer (str)
      2: base_sha256 (32 raw bytes)
      3: loras (list of [name, 32 raw bytes])
      4: delta_sha256 (32 raw bytes)
      5: state_sha256 (32 raw bytes)
      6: transfer_mode (0=text_replay, 1=raw_state)
      7: token_count (int)
    """
    state_blob = zlib.compress(pack_tokens(token_ids), level=9)
    delta_sha = sha256_bytes(delta_bytes)
    state_sha = sha256_bytes(state_blob)

    manifest = {
        0: hop_id,
        1: src_peer,
        2: base_sha256_bytes,
        3: [[n, h] for n, h in lora_hashes],
        4: delta_sha,
        5: state_sha,
        6: 1 if transfer_mode == "raw_state" else 0,
        7: len(token_ids),
    }
    blobs = {
        delta_sha.hex(): delta_bytes,
        state_sha.hex(): state_blob,
    }
    return manifest, blobs
