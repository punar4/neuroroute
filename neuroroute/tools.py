"""Tools the executor can call. Currently: a safe arithmetic evaluator for answer checking."""
from __future__ import annotations

import ast
import operator
import re

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
}


def safe_eval(expr: str) -> float:
    """Evaluate + - * / ** % ( ) on numbers only. Raises ValueError on anything else."""
    expr = expr.replace(",", "").replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    if len(expr) > 200:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")

    return float(ev(tree))


_FINAL = re.compile(r"FINAL:\s*([-−]?[\d,]*\.?\d+)", re.I)
_EXPR = re.compile(r"EXPR:\s*(.+)", re.I)
_NUM = re.compile(r"[-−]?\d[\d,]*\.?\d*")


def parse_number(s: str) -> float | None:
    try:
        return float(s.replace(",", "").replace("−", "-"))
    except (ValueError, AttributeError):
        return None


def extract_final(answer: str) -> float | None:
    """The number after FINAL:, else the last number in the text."""
    m = _FINAL.search(answer)
    if m:
        return parse_number(m.group(1))
    nums = _NUM.findall(answer)
    return parse_number(nums[-1]) if nums else None


def arithmetic_check(answer: str) -> dict:
    """Recompute EXPR and compare it with FINAL. Returns {'status': 'pass'|'fail'|'n/a', ...}."""
    fm, em = _FINAL.search(answer), _EXPR.search(answer)
    if not fm or not em:
        return {"status": "n/a"}
    final = parse_number(fm.group(1))
    try:
        value = safe_eval(em.group(1).strip().rstrip("."))
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return {"status": "fail", "reason": f"bad expression: {exc}"}
    ok = final is not None and abs(value - final) <= max(1e-6, 1e-4 * abs(value))
    return {"status": "pass" if ok else "fail", "final": final, "computed": value}


def strip_tool_lines(answer: str) -> str:
    """Hide the EXPR line from end users (FINAL stays: it's the answer)."""
    return _EXPR.sub("", answer).strip()
