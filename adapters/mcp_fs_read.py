"""Allowlisted read-only local filesystem MCP adapter (stdin JSON -> stdout JSON)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

MAX_READ_BYTES = 16_384


def main():
    req = json.loads(sys.stdin.read() or "{}")
    target = req.get("path", "")
    allowed = req.get("sandbox", {}).get("allowed_roots", [])

    if not target or not allowed:
        print(json.dumps({"pass": False, "score": 0.0, "feedback": "missing_path_or_sandbox", "artifacts": []}))
        return

    resolved = Path(target).resolve(strict=False)
    inside = False
    for root in allowed:
        try:
            resolved.relative_to(Path(root).resolve(strict=False))
            inside = True
            break
        except ValueError:
            continue

    if not inside:
        print(json.dumps({"pass": False, "score": -1e9, "feedback": f"denied_outside_sandbox:{target}", "artifacts": []}))
        return

    if not resolved.is_file():
        print(json.dumps({"pass": False, "score": 0.0, "feedback": "file_not_found", "artifacts": []}))
        return

    text = resolved.read_bytes()[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    print(json.dumps({"pass": True, "score": 1.0, "feedback": text, "artifacts": [str(resolved)]}))


if __name__ == "__main__":
    main()
