"""Safe allowlist-backed file write/patch MCP adapter (stdin JSON -> stdout JSON)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fs_tools import LocalFilePolicy


def main():
    req = json.loads(sys.stdin.read() or "{}")
    policy_path = req.get("policy_path")
    if not policy_path:
        print(json.dumps({"pass": False, "status": "denied", "score": -1e9, "feedback": "missing_policy_path"}))
        return
    pol = LocalFilePolicy(policy_path)
    res = pol.fs_write(
        str(req.get("path", "")),
        str(req.get("content", "")),
        patch_target=req.get("patch_target"),
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
