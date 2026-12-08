import asyncio

import pytest

from neuroroute.calibrate import fit_quality, fit_thresholds
from neuroroute.confidence import answers_agree, combine, parse_verifier
from neuroroute.executor import DAGError, run_dag, topo_levels
from neuroroute.schemas import Node, NodeTrace, RouteRequest
from neuroroute.signals import extract
from neuroroute.tools import arithmetic_check, extract_final, safe_eval
from eval.judge import exact_match


def test_signals_flag_risk_and_math():
    s = extract(RouteRequest(query="Someone used my card without permission. Is this fraud?"))
    assert s.risk_score > 0 and "fraud" in s.risk_terms
    m = extract(RouteRequest(query="I pay 3 bills of 450 each. How much in total?"))
    assert m.math_score >= 0.5
    easy = extract(RouteRequest(query="hello there"))
    assert easy.risk_score == 0 and easy.math_score == 0


def test_signals_do_not_match_word_fragments():
    # "fir" (police report) must not match "first"
    s = extract(RouteRequest(query="What is the first step to open an account?"))
    assert s.risk_terms == []


def test_safe_eval_allows_arithmetic_only():
    assert safe_eval("(2 + 3) * 4 - 1") == 19
    assert safe_eval("1,200 / 4") == 300
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('ls')")
    with pytest.raises(ValueError):
        safe_eval("9 ** 9999")


def test_arithmetic_check_and_final():
    ok = "Steps...\nFINAL: 600\nEXPR: 30000*0.015 + 15000*0.01"
    assert arithmetic_check(ok)["status"] == "pass"
    bad = "FINAL: 700\nEXPR: 30000*0.015 + 15000*0.01"
    assert arithmetic_check(bad)["status"] == "fail"
    assert arithmetic_check("no numbers")["status"] == "n/a"
    assert extract_final("so the total is 1,250 rupees") == 1250


def test_exact_match_tolerance():
    assert exact_match("FINAL: 10432.80", 10432.8)
    assert not exact_match("FINAL: 10400", 10432.8)


def test_confidence_helpers():
    assert answers_agree("FINAL: 42", "the answer is 42")
    assert not answers_agree("FINAL: 42", "FINAL: 41")
    assert parse_verifier("looks right\nSCORE: 0.85") == 0.85
    assert combine({"prior": 1.0, "verify": 0.0}) == pytest.approx(0.2)


def test_topo_levels_parallel_and_cycles():
    nodes = [Node(id="a", type="retrieve"), Node(id="b", type="vision"),
             Node(id="c", type="generate", deps=["a", "b"])]
    levels = topo_levels(nodes)
    assert [sorted(n.id for n in lvl) for lvl in levels] == [["a", "b"], ["c"]]
    with pytest.raises(DAGError):
        topo_levels([Node(id="x", type="tool", deps=["y"]), Node(id="y", type="tool", deps=["x"])])


def test_run_dag_runs_independent_nodes_concurrently():
    order = []

    async def slow(node, ctx):
        order.append(("start", node.id))
        await asyncio.sleep(0.05)
        order.append(("end", node.id))
        return NodeTrace(id=node.id, type=node.type, label=node.id)

    async def failing(node, ctx):
        raise RuntimeError("provider down")

    nodes = [Node(id="a", type="retrieve"), Node(id="b", type="vision"), Node(id="c", type="tool", deps=["a"])]
    traces = asyncio.run(run_dag(nodes, {"retrieve": slow, "vision": slow, "tool": failing}, {}))
    assert order[:2] == [("start", "a"), ("start", "b")]        # a and b started together
    assert {t.id: t.status for t in traces}["c"] == "error"      # a failing node doesn't crash the run


def test_calibration_fits_thresholds_and_quality():
    runs = []
    for i in range(200):
        conf = i / 200
        runs.append({"difficulty": "easy", "risk": "low", "tier": 1, "confidence": conf, "correct": conf >= 0.5})
    th = fit_thresholds(runs, alpha=0.1, delta=0.1)
    assert 0.45 <= th["*|low"] <= 0.56             # everything above 0.5 is right
    assert "easy|low" not in th                    # per-difficulty bars only on request
    assert "easy|low" in fit_thresholds(runs, alpha=0.1, delta=0.1, by_difficulty=True)
    q = fit_quality(runs, max_tier=3)
    assert all(q["easy"][i] <= q["easy"][i + 1] for i in range(2))   # monotone in tier


def test_thresholds_refuse_when_evidence_is_too_thin():
    # 6 accepted answers, all right: the error bound is still far above 10%, so no bar is set
    runs = [{"difficulty": "hard", "risk": "high", "tier": 2, "confidence": 0.9, "correct": True}] * 6
    assert "*|high" not in fit_thresholds(runs, alpha=0.1, delta=0.1)


def test_clopper_pearson_matches_closed_form():
    from neuroroute.calibrate import clopper_pearson_upper
    # zero errors in n: upper bound = 1 - delta^(1/n)
    assert clopper_pearson_upper(0, 20, 0.1) == pytest.approx(1 - 0.1 ** (1 / 20), abs=1e-6)
    assert clopper_pearson_upper(5, 5, 0.1) == 1.0
    assert clopper_pearson_upper(2, 100, 0.1) > 0.02


def test_isotonic_fit_is_monotone_and_calibrated():
    from neuroroute.calibrate import isotonic_fit
    from neuroroute.planner import Calibration
    xs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    ys = [0, 0, 1, 0, 0, 1, 1, 0, 1, 1]
    kx, ky = isotonic_fit(xs, ys)
    assert all(a <= b for a, b in zip(ky, ky[1:]))
    cal = Calibration(path=__import__("pathlib").Path("/nonexistent"))
    cal.isotonic = {"1": [kx, ky]}
    assert cal.calibrate_conf(1, 0.05) == ky[0] and cal.calibrate_conf(1, 0.99) == ky[-1]
    assert cal.calibrate_conf(2, 0.42) == 0.42           # no curve for tier 2 -> unchanged


def test_estimator_predicts_per_tier_success_from_neighbours():
    import asyncio as _a
    from neuroroute.config import get_settings
    from neuroroute.embeddings import get_embedder
    from neuroroute.estimator import Estimator
    from neuroroute.signals import extract
    memory = [{"query": f"what is the refund time for order {i}", "tier": 2,
               "correct_by_tier": {"1": 0, "2": 1, "3": 1}} for i in range(5)]
    est = Estimator(get_settings(), memory)
    q = "what is the refund time for order 7"
    sig = extract(RouteRequest(query=q))
    e = _a.run(est.estimate(sig, get_embedder().encode([q])[0]))
    assert e.knn_success["1"] == 0.0 and e.knn_success["2"] == 1.0 and e.knn_weight > 0
