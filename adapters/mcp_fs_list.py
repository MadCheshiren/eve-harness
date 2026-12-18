"""Allowlisted folder listing MCP adapter (stdin JSON -> stdout JSON)."""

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
    allowed = req.get("sandbox", {}).get("allowed_roots", [])
    if policy_path:
        pol = LocalFilePolicy(policy_path)
    else:
        pol = LocalFilePolicy(str(Path(allowed[0]) / ".eve_tmp_policy.json") if allowed else ".eve_tmp_policy.json", read_roots=allowed)
    print(json.dumps(pol.fs_list(str(req.get("path", "")))))


if __name__ == "__main__":
    main()
