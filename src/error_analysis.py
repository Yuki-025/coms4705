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
_CALC = re.compile(
    rf"(?<![\d.\w])\$?({_NUM})\s*(\\times|\\cdot|\\div|[+\-*x×/÷])\s*\$?({_NUM})\s*=\s*\$?({_NUM})(?![\d])"
)


def _f(s: str) -> float:
    return float(s.replace(",", ""))


def wrong_calculations(text: str) -> list[str]:
    """Return the simple binary calculations 'a op b = c' in text whose result is wrong."""
    bad = []
    for a, op, b, c in _CALC.findall(text):
        try:
            val = _OPS[op](_f(a), _f(b))
        except (ValueError, KeyError):
            continue
        if val is None:
            continue
        cv = _f(c)
        # allow rounding: relative 1% or absolute 0.01
        if abs(val - cv) > max(0.01, 0.01 * abs(val)):
            bad.append(f"{a} {op} {b} = {c}  (actually {round(val, 4)})")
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
            "correct_with_slip": correct_with_slip}
