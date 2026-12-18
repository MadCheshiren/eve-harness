"""Deterministic safe arithmetic verifier adapter (stdin JSON -> stdout JSON)."""

from __future__ import annotations

import ast
import json
import operator
import sys

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.operand))
    raise ValueError("unsupported_expression")


def main():
    req = json.loads(sys.stdin.read() or "{}")
    candidate = str(req.get("candidate", "")).strip()
    target = req.get("params", {}).get("target")
    try:
        val = safe_eval(ast.parse(candidate, mode="eval").body)
    except Exception as exc:
        print(json.dumps({"pass": False, "score": -1e9, "feedback": f"bad_expr:{exc}", "artifacts": []}))
        return

    if target is None:
        print(json.dumps({"pass": True, "score": val, "feedback": f"value={val}", "artifacts": []}))
        return

    err = abs(val - float(target))
    score = 1.0 / (1.0 + err)
    ok = err < 1e-6
    print(json.dumps({"pass": ok, "score": round(score, 6), "feedback": f"value={val} target={target} err={err:.6g}", "artifacts": []}))


if __name__ == "__main__":
    main()
