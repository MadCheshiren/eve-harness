"""Deterministic JSON schema and exact-copy verifier adapter (stdin JSON -> stdout JSON)."""

from __future__ import annotations

import json
import sys


def main():
    req = json.loads(sys.stdin.read() or "{}")
    candidate = str(req.get("candidate", "")).strip()
    required_keys = req.get("params", {}).get("required_keys", [])
    expected_values = req.get("params", {}).get("expected_values", {})

    try:
        obj = json.loads(candidate)
        if not isinstance(obj, dict):
            raise ValueError("not_a_json_object")
    except Exception as exc:
        print(json.dumps({"pass": False, "score": 0.0, "feedback": f"invalid_json:{exc}", "artifacts": []}))
        return

    missing = [k for k in required_keys if k not in obj]
    if missing:
        print(json.dumps({"pass": False, "score": 0.25, "feedback": f"missing_keys:{missing}", "artifacts": []}))
        return

    mismatches = [k for k, v in expected_values.items() if obj.get(k) != v]
    if mismatches:
        score = max(0.3, 1.0 - (len(mismatches) / max(len(expected_values), 1)) * 0.7)
        print(json.dumps({"pass": False, "score": round(score, 3), "feedback": f"mismatched_values:{mismatches}", "artifacts": []}))
        return

    print(json.dumps({"pass": True, "score": 1.0, "feedback": "exact_json_match", "artifacts": []}))


if __name__ == "__main__":
    main()
