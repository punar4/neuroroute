"""Grades answers: exact numeric match, or an LLM judge against the reference."""
from __future__ import annotations

import re

from neuroroute.prompts import judge_messages
from neuroroute.tools import extract_final

VERDICT = re.compile(r"VERDICT:\s*(CORRECT|INCORRECT)", re.I)


def exact_match(answer: str, expected: float, rel_tol: float = 1e-3) -> bool:
    got = extract_final(answer or "")
    if got is None:
        return False
    return abs(got - expected) <= max(0.01, rel_tol * abs(expected))


async def llm_judge(provider, spec, question: str, reference: str, answer: str) -> tuple[bool | None, str]:
    res = await provider.chat(spec.id, judge_messages(question, reference, answer), temperature=0.0,
                              max_tokens=spec.max_tokens)
    m = VERDICT.search(res.text)
    if not m:
        return None, res.text[:200]
    return m.group(1).upper() == "CORRECT", res.text.split("\n")[0][:200]


async def grade(item: dict, answer: str, provider, spec) -> tuple[bool | None, str]:
    if item["scoring"] == "exact":
        return exact_match(answer, float(item["answer"])), "exact"
    return await llm_judge(provider, spec, item["query"], item["reference"], answer)
