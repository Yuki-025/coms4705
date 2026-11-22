"""Quick error analysis of a text-only (CoT) run.

For each wrong GSM8K answer, classify it as:
  no_box        - no \\boxed{} answer at all (often generation ran out of tokens)
  arithmetic    - at least one written calculation "a op b = c" in the response is wrong
                  (the reasoning may be fine; a calculator would have fixed it)
  other         - every checked calculation is right, so the error is in the reasoning / setup

Usage (Colab):
    from src.error_analysis import analyze
    stats = analyze(f"{RESULTS_DIR}/base_cot/gsm8k_test.jsonl", show=3)
"""
from __future__ import annotations

import json
import random
import re

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
        "x": lambda a, b: a * b, "×": lambda a, b: a * b, "\\times": lambda a, b: a * b,
        "\\cdot": lambda a, b: a * b, "/": lambda a, b: a / b if b else None,
        "÷": lambda a, b: a / b if b else None, "\\div": lambda a, b: a / b if b else None}
_OP = r"(?:\\times|\\cdot|\\div|[+\-*x×/÷])"
# A whole chain "n op n op ... op n = c", e.g. "300 + 150 + 75 = 425" or "4 * 60 + 90 = 330".
_CALC = re.compile(
    rf"\$?({_NUM}(?:\s*{_OP}\s*\$?{_NUM})+)\s*=\s*\$?({_NUM})(?![\d.,]*\d)"
)
_PY_OP = {"\\times": "*", "\\cdot": "*", "\\div": "/", "x": "*", "×": "*", "÷": "/"}


def _f(s: str) -> float:
    return float(s.replace(",", ""))


def _skip_context(text: str, start: int) -> bool:
    """Skip a chain that continues a bigger expression on its left (operator, bracket, letter,
    exponent, fraction), since then we only see part of it, e.g. '(2 + 3) x 4 = 20'."""
    before = text[max(0, start - 8):start].rstrip(" $")
    if not before:
        return False
    return bool(re.search(r"([+\-*/×÷^()\[\]{}a-zA-Z_]|\\times|\\cdot|\\div|\d)$", before))


def _eval_chain(expr: str) -> float | None:
    s = expr.replace("$", "")
    for k, v in _PY_OP.items():
        s = s.replace(k, v)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    if not re.fullmatch(r"[\d.\s+\-*/]+", s):
        return None
    try:
        return float(eval(s, {"__builtins__": {}}, {}))  # only digits and + - * / reach here
    except (SyntaxError, ZeroDivisionError, ValueError):
        return None


def wrong_calculations(text: str) -> list[str]:
    """Return the written calculations 'a op b [op c ...] = d' in text whose result is wrong."""
    bad = []
    # LaTeX math delimiters \[ \] \( \) wrap most calculations; they are not real brackets.
    text = re.sub(r"\\[\[\]()]", "  ", text)
    for m in _CALC.finditer(text):
        if _skip_context(text, m.start()):
            continue
        expr, c = m.group(1), m.group(2)
        val = _eval_chain(expr)
        if val is None:
            continue
        cv = _f(c)
        # allow rounding: relative 1% or absolute 0.01
        if abs(val - cv) > max(0.01, 0.01 * abs(val)):
            bad.append(f"{' '.join(expr.split())} = {c}  (actually {round(val, 4)})")
    return bad


def classify(rec: dict) -> tuple[str, list[str]]:
    resp, pred = rec["responses"][0], rec["preds"][0]
    if pred is None:
        return "no_box", []
    bad = wrong_calculations(resp)
    return ("arithmetic", bad) if bad else ("other", [])


def analyze(path: str, show: int = 3, seed: int = 0) -> dict:
    recs = [json.loads(l) for l in open(path)]
    wrong = [r for r in recs if not r["correct"][0]]
    groups: dict[str, list] = {"no_box": [], "arithmetic": [], "other": []}
    for r in wrong:
        cat, bad = classify(r)
        groups[cat].append((r, bad))

    n, nw = len(recs), len(wrong)
    print(f"{n} questions, {nw} wrong ({nw / n:.1%})\n")
    for cat, items in groups.items():
        print(f"  {cat:<11} {len(items):>4}  ({len(items) / max(1, nw):.1%} of errors)")
    correct_with_slip = sum(bool(wrong_calculations(r["responses"][0])) for r in recs if r["correct"][0])
    print(f"\n  (correct answers that still contain a wrong calculation: {correct_with_slip})")
    from .verifier import is_correct
    nobox_right = sum(is_correct(r["responses"][0], r["answer"], "gsm8k", strict=False)
                      for r, _ in groups["no_box"])
    lenient = (n - nw + nobox_right) / n
    print(f"  no_box answers whose last number is correct: {nobox_right}/{len(groups['no_box'])}")
    print(f"  strict accuracy {(n - nw) / n:.1%}  vs  lenient (last number if no box) {lenient:.1%}")

    rng = random.Random(seed)
    for cat in ("arithmetic", "other", "no_box"):
        items = groups[cat]
        if not items or not show:
            continue
        print(f"\n===== examples: {cat} =====")
        for r, bad in rng.sample(items, min(show, len(items))):
            print(f"\n[{r['id']}] gold={r['answer']}  pred={r['preds'][0]}")
            if bad:
                print("  wrong calculation(s):", "; ".join(bad[:3]))
            print("  ...", r["responses"][0][-400:].replace("\n", " "))
    return {"n": n, "n_wrong": nw, **{k: len(v) for k, v in groups.items()},
            "correct_with_slip": correct_with_slip, "nobox_right": nobox_right,
            "lenient_accuracy": lenient}
