"""MATH training set (levels 1-3) for GRPO training.

Writes data/math_train_l123.jsonl with the same fields as src/data.py:
    id, dataset ("math"), question, answer, level, subject

Source: the MATH *train* split (Hendrycks et al., 2021). MATH-500 comes from the MATH
*test* split, so there should be no overlap; we still drop any problem whose text
also appears in math500.jsonl, just to be safe.

Usage:
    from src.math_train import prepare_math_train
    prepare_math_train("/path/to/data")          # needs data/math500.jsonl to exist
"""
from __future__ import annotations

import json
import os
import re

from .verifier import extract_boxed

LEVELS = (1, 2, 3)
OUT_NAME = "math_train_l123"

# Two copies of the same dataset on the HuggingFace Hub; we try them in order.
_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
             "number_theory", "prealgebra", "precalculus"]


def _load_raw_math_train() -> list[dict]:
    """Return raw MATH train rows with keys: problem, solution, level, type."""
    from datasets import load_dataset

    try:
        rows = []
        for subject in _SUBJECTS:
            ds = load_dataset("EleutherAI/hendrycks_math", subject, split="train")
            rows.extend(dict(r) for r in ds)
        print(f"Loaded EleutherAI/hendrycks_math: {len(rows)} train problems")
        return rows
    except Exception as e:  # fall back to a single-config copy
        print(f"EleutherAI/hendrycks_math failed ({type(e).__name__}: {e}); trying MATH-lighteval")
        ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
        rows = [dict(r) for r in ds]
        print(f"Loaded DigitalLearningGmbH/MATH-lighteval: {len(rows)} train problems")
        return rows


def _parse_level(level) -> int | None:
    """'Level 3' -> 3; 'Level ?' or anything else -> None."""
    m = re.search(r"(\d)", str(level))
    return int(m.group(1)) if m else None


def _norm(text: str) -> str:
    """Whitespace-insensitive key for overlap checks."""
    return re.sub(r"\s+", " ", text).strip()


def build_rows(raw: list[dict], levels=LEVELS, exclude_questions: set[str] = frozenset()) -> tuple[list[dict], dict]:
    """Keep problems of the given levels that have a boxed answer and are not excluded."""
    rows, skipped = [], {"level": 0, "no_boxed_answer": 0, "overlap": 0}
    for i, r in enumerate(raw):
        level = _parse_level(r.get("level"))
        if level not in levels:
            skipped["level"] += 1
            continue
        answer = extract_boxed(r["solution"])          # gold answer = last \boxed{} in the solution
        if not answer:
            skipped["no_boxed_answer"] += 1
            continue
        if _norm(r["problem"]) in exclude_questions:
            skipped["overlap"] += 1
            continue
        rows.append({"id": f"math-train-{i}", "dataset": "math",
                     "question": r["problem"], "answer": answer,
                     "level": level, "subject": r.get("type")})
    return rows, skipped


def prepare_math_train(data_dir: str, levels=LEVELS) -> dict:
    """Download MATH train, filter to `levels`, drop MATH-500 overlap, write jsonl."""
    math500_path = os.path.join(data_dir, "math500.jsonl")
    if not os.path.exists(math500_path):
        raise FileNotFoundError(f"{math500_path} not found; run src.data.prepare_all first")
    with open(math500_path) as f:
        math500 = {_norm(json.loads(line)["question"]) for line in f}

    rows, skipped = build_rows(_load_raw_math_train(), levels, math500)

    out_path = os.path.join(data_dir, f"{OUT_NAME}.jsonl")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_level = {lv: sum(r["level"] == lv for r in rows) for lv in levels}
    summary = {"written": len(rows), "by_level": by_level, "skipped": skipped, "path": out_path}
    print(summary)
    return summary
