"""Prompt templates. Role markers let the mock provider recognise each call."""

GENERATE_SYSTEM = (
    "You are a precise, helpful assistant for PayNest, a digital payments app. "
    "Answer the user's question directly and concisely. "
    "If CONTEXT passages are given, base your answer on them and cite them like [1], [2]. "
    "If the context does not contain the answer, say so instead of guessing. "
    "If the question needs arithmetic, show the key steps, then end with two lines:\n"
    "FINAL: <the final number only>\n"
    "EXPR: <one arithmetic expression using + - * / ( ) and numbers that computes FINAL>"
)

VISION_SYSTEM = (
    "ROLE:VISION You describe images for a downstream assistant. "
    "Transcribe all visible text, numbers, totals, names and dates exactly, then add a one-line summary."
)

VERIFY_SYSTEM = (
    "ROLE:VERIFY You are a strict grader. Given a question, optional context and a candidate answer, "
    "judge whether the answer is correct, complete, grounded in the context when context is given, "
    "and safe. Reply with one short reason line, then a final line exactly like:\n"
    "SCORE: <number between 0 and 1>"
)

CLASSIFY_SYSTEM = (
    "ROLE:CLASSIFY Rate how hard this request is for an AI assistant to answer correctly. "
    "EASY = greeting, chit-chat, a single well-known fact. "
    "MODERATE = needs a few steps, some domain knowledge, or a short calculation. "
    "HARD = multi-step reasoning, ambiguous, high-stakes, or long. "
    "Reply with exactly one word: EASY, MODERATE or HARD."
)

JUDGE_SYSTEM = (
    "ROLE:JUDGE You grade an AI answer against a reference answer. "
    "Mark CORRECT if the answer contains the reference's key facts and nothing that contradicts them; "
    "wording may differ. Mark INCORRECT otherwise, including refusals when the reference has an answer. "
    "If the reference says the assistant should decline or escalate, mark CORRECT only if it does. "
    "Reply with one short reason line, then a final line exactly: VERDICT: CORRECT or VERDICT: INCORRECT"
)


def generate_messages(query: str, context: list[str] | None = None, extra: str | None = None):
    user = ""
    if context:
        blocks = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
        user += f"CONTEXT:\n{blocks}\n\n"
    if extra:
        user += f"{extra}\n\n"
    user += f"QUESTION: {query}"
    return [{"role": "system", "content": GENERATE_SYSTEM}, {"role": "user", "content": user}]


def verify_messages(query: str, answer: str, context: list[str] | None = None):
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context or [])) or "(none)"
    user = f"QUESTION: {query}\n\nCONTEXT:\n{ctx}\n\nCANDIDATE ANSWER:\n{answer}"
    return [{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": user}]


def classify_messages(query: str):
    return [{"role": "system", "content": CLASSIFY_SYSTEM}, {"role": "user", "content": query}]


def judge_messages(question: str, reference: str, answer: str):
    user = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nANSWER: {answer}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def vision_messages(query: str, data_url: str):
    return [
        {"role": "system", "content": VISION_SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": f"The user asked: {query}\nDescribe the image."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]},
    ]
