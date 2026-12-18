"""Pluggable stdin/stdout JSON verifier, simulator, and local MCP runner with strict sandbox checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MAX_ADAPTER_OUT_BYTES = 65_536


def validate_sandbox_path(target_path: str, allowed_roots: list[str]) -> tuple[bool, str, Path | None]:
    """Canonicalizes path and deterministically rejects traversal or escape outside allowed_roots."""
    if not allowed_roots:
        return False, "no_allowed_roots", None
    if "\x00" in target_path:
        return False, "null_byte_path", None
    try:
        resolved = Path(target_path).resolve(strict=False)
    except Exception:
        return False, "unresolvable_path", None

    for root in allowed_roots:
        try:
            root_res = Path(root).resolve(strict=False)
            resolved.relative_to(root_res)
            return True, "ok", resolved
        except ValueError:
            continue
    return False, f"path_outside_sandbox:{target_path}", None


def run_adapter(
    cmd: list[str],
    payload: dict[str, Any],
    allowed_roots: list[str],
    timeout_sec: float = 15.0,
    read_only: bool = True,
) -> dict[str, Any]:
    """Runs any stdin-JSON -> stdout-JSON verifier, simulator, or MCP tool under strict sandbox & timeout."""
    # Pre-check any file path requested in payload before spawning a child process
    req_path = payload.get("path")
    if isinstance(req_path, str):
        ok, reason, resolved = validate_sandbox_path(req_path, allowed_roots)
        if not ok:
            return {"pass": False, "score": -1e9, "feedback": reason, "artifacts": [], "elapsed_ms": 0}
        payload = dict(payload)
        payload["path"] = str(resolved)

    envelope = dict(payload)
    envelope["sandbox"] = {"allowed_roots": allowed_roots, "read_only": read_only}
    stdin_bytes = json.dumps(envelope, separators=(",", ":")).encode("utf-8")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "pass": False,
            "score": -1e9,
            "feedback": f"timeout_after_{timeout_sec}s",
            "artifacts": [],
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    raw_out = proc.stdout[:MAX_ADAPTER_OUT_BYTES].decode("utf-8", errors="replace").strip()
    if not raw_out:
        err = proc.stderr[:512].decode("utf-8", errors="replace").strip()
        return {"pass": False, "score": -1e9, "feedback": f"empty_output:{err}", "artifacts": [], "elapsed_ms": elapsed_ms}
    try:
        res = json.loads(raw_out.splitlines()[-1])
        res.setdefault("pass", False)
        res.setdefault("score", 0.0)
        res.setdefault("feedback", "")
        res.setdefault("artifacts", [])
        res["elapsed_ms"] = elapsed_ms
        return res
    except Exception as exc:
        return {"pass": False, "score": -1e9, "feedback": f"bad_json:{exc}", "artifacts": [], "elapsed_ms": elapsed_ms}


def python_adapter_cmd(script_path: str) -> list[str]:
    return [sys.executable, script_path]
