"""Security tests, named after the finding IDs in docs/SECURITY.md. Each fails on the pre-hardening code."""
import base64
import time

import pytest

from neuroroute.tools import arithmetic_check, safe_eval


@pytest.mark.parametrize("expr", [
    "((((9)**10)**10)**10)**10",
    "(" * 12 + "9" + ")**10" * 12,
    "9**10**10",
    "1e300*1e300",
    "2*" * 40 + "2",
])
def test_s7_safe_eval_is_bounded(expr):
    t = time.perf_counter()
    with pytest.raises(ValueError):
        safe_eval(expr)
    assert time.perf_counter() - t < 0.05


def test_s7_arithmetic_check_still_works():
    assert arithmetic_check("FINAL: 8500\nEXPR: 2000*6-3500")["status"] == "pass"
    assert arithmetic_check("FINAL: 1\nEXPR: ((((9)**10)**10)**10)**10")["status"] == "fail"
