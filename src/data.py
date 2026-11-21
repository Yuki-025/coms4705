"""Load GSM8K and MATH-500, carve out a dev set, and build prompts.

Usage in Colab (run once, saves to Drive so nobody has to redo it):

    from src.data import prepare_all
    prepare_all("/content/drive/MyDrive/coms4705-project/data")

Then everyone just does:

    from src.data import load_split
    train = load_split(DATA_DIR, "gsm8k_train")   # list of {"id","question","answer"}

Every record has: id, question, answer (gold final answer as a string), dataset.
"""
from __future__ import annotations

import json
import os
import random

from .verifier import extract_gsm8k_reference

DEV_SIZE = 500
SEED = 0

# One instruction used everywhere so all experiments are comparable.
COT_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "Put your final answer within \\boxed{}."
)


def _write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split(data_dir: str, name: str) -> list[dict]:
    with open(os.path.join(data_dir, f"{name}.jsonl")) as f:
        return [json.loads(line) for line in f]


def prepare_all(data_dir: str) -> dict[str, int]:
    """Download datasets and write gsm8k_train / gsm8k_dev / gsm8k_test / math500 as jsonl."""
    from datasets import load_dataset

    os.makedirs(data_dir, exist_ok=True)
    gsm = load_dataset("openai/gsm8k", "main")

    def gsm_rows(split):
        return [
            {"id": f"gsm8k-{split}-{i}", "dataset": "gsm8k",
             "question": ex["question"], "answer": extract_gsm8k_reference(ex["answer"]),
             "solution": ex["answer"]}
            for i, ex in enumerate(gsm[split])
        ]

    train_all = gsm_rows("train")
    rng = random.Random(SEED)
    idx = list(range(len(train_all)))
    rng.shuffle(idx)
    dev_idx = set(idx[:DEV_SIZE])
    train = [r for i, r in enumerate(train_all) if i not in dev_idx]
    dev = [r for i, r in enumerate(train_all) if i in dev_idx]
    test = gsm_rows("test")

    math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    math_rows = [
        {"id": f"math500-{i}", "dataset": "math500",
         "question": ex["problem"], "answer": ex["answer"],
         "level": ex.get("level"), "subject": ex.get("subject")}
        for i, ex in enumerate(math)
    ]

    splits = {"gsm8k_train": train, "gsm8k_dev": dev, "gsm8k_test": test, "math500": math_rows}
    for name, rows in splits.items():
        _write_jsonl(os.path.join(data_dir, f"{name}.jsonl"), rows)
    return {k: len(v) for k, v in splits.items()}


def build_messages(question: str, instruction: str = COT_INSTRUCTION) -> list[dict]:
    return [{"role": "user", "content": f"{instruction}\n\n{question}"}]


def build_prompt(tokenizer, question: str, instruction: str = COT_INSTRUCTION) -> str:
    """Chat-formatted prompt string for Qwen2.5-Instruct (feed to vLLM)."""
    return tokenizer.apply_chat_template(
        build_messages(question, instruction), tokenize=False, add_generation_prompt=True
    )
