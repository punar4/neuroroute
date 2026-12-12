"""Tools the executor can call. Currently: a safe arithmetic evaluator for answer checking."""
from __future__ import annotations

import ast
import math
import operator
import re

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
}


MAX_EXPR_CHARS = 200
MAX_NODES = 64          # operators + numbers in one expression
MAX_DEPTH = 16          # nesting depth
MAX_MAGNITUDE = 1e15    # any intermediate or final value
MAX_EXPONENT = 10


def safe_eval(expr: str) -> float:
    """Evaluate + - * / ** % // ( ) on numbers only. Raises ValueError on anything else.

    Bounded so a model-written (or attacker-written) expression can't hang or exhaust the
    server: size, node count and nesting are capped, every intermediate result must stay below
    MAX_MAGNITUDE, and a power is only computed once its result is known to fit."""
    expr = expr.replace(",", "").replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ValueError("expression too complex")

    def bounded(v):
        if isinstance(v, complex) or not math.isfinite(float(v)) or abs(v) > MAX_MAGNITUDE:
            raise ValueError("value out of range")
        return v

    def ev(node, depth=0):
        if depth > MAX_DEPTH:
            raise ValueError("expression nested too deeply")
        if isinstance(node, ast.Expression):
            return ev(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return bounded(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left, depth + 1), ev(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT:
                    raise ValueError("exponent too large")
                if left == 0 and right < 0:
                    raise ValueError("division by zero")
                # |left| ** right must fit before it is computed
                if right > 0 and left != 0 and right * math.log10(abs(left)) > math.log10(MAX_MAGNITUDE):
                    raise ValueError("value out of range")
            return bounded(_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return bounded(_OPS[type(node.op)](ev(node.operand, depth + 1)))
        raise ValueError(f"unsupported expression: {type(node).__name__}")

    return float(ev(tree))


_FINAL = re.compile(r"FINAL:\s*([-−]?[\d,]*\.?\d+)", re.IGNORECASE)
_EXPR = re.compile(r"EXPR:\s*(.+)", re.IGNORECASE)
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
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError) as exc:
        return {"status": "fail", "reason": f"bad expression: {exc}"}
    ok = final is not None and abs(value - final) <= max(1e-6, 1e-4 * abs(value))
    return {"status": "pass" if ok else "fail", "final": final, "computed": value}


def strip_tool_lines(answer: str) -> str:
    """Hide the EXPR line from end users (FINAL stays: it's the answer)."""
    return _EXPR.sub("", answer).strip()
