"""Evaluation with vLLM. Saves, for every run, under results/<run_name>/:
    config.json        - model, adapter, decoding settings, timing (GPU-hours)
    <split>.jsonl      - every question with the full model response(s) and correctness
    metrics.json       - accuracy (+ tool stats, maj@k / pass@k when n > 1)
and appends one row per split to results/summary.csv.

Typical use (Colab):
    from src.evaluate import load_llm, evaluate
    llm, tok = load_llm()                                   # base model
    evaluate(llm, tok, "base_cot", ["gsm8k_test", "math500"], DATA_DIR, RESULTS_DIR)

Evaluate a trained LoRA checkpoint (no retraining needed):
    llm, tok = load_llm(enable_lora=True)
    evaluate(llm, tok, "text_grpo_step50", [...], DATA_DIR, RESULTS_DIR,
             adapter_path=".../checkpoints/text_grpo/step_50")

Tool prompting: pass generate_fn=generate_with_tool (Yonghan's rollout,
signature: generate_fn(llm, prompts, sampling_params, lora_request) -> list[list[str]]).
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from collections import Counter

from .data import COT_INSTRUCTION, build_prompt, load_split
from .verifier import extract_answer, is_correct

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_TOKENS = {"gsm8k": 1024, "math500": 2048}


def load_llm(model_name: str = MODEL_NAME, enable_lora: bool = False, dtype: str = "auto",
             gpu_memory_utilization: float = 0.85, max_model_len: int = 4096):
    """dtype='auto' uses bf16 on L4/A100. On a free-Colab T4 pass dtype='float16'."""
    from vllm import LLM
    llm = LLM(model=model_name, dtype=dtype, enable_lora=enable_lora, max_lora_rank=64,
              gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, seed=0)
    return llm, llm.get_tokenizer()


def _default_generate(llm, prompts, sampling_params, lora_request=None):
    outs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    return [[c.text for c in o.outputs] for o in outs]


def _tool_stats(responses: list[str]) -> dict:
    """Share of responses that call the tool, and share of tool calls that executed without error."""
    used = [r for r in responses if "<code>" in r]
    outputs = [o for r in used for o in re.findall(r"<interpreter>(.*?)</interpreter>", r, re.S)]
    err = [o for o in outputs if re.search(r"Error|Traceback|Timeout", o)]
    return {
        "tool_call_rate": len(used) / max(1, len(responses)),
        "n_code_blocks": len(outputs),
        "exec_success_rate": (1 - len(err) / len(outputs)) if outputs else None,
    }


def evaluate(llm, tokenizer, run_name: str, splits: list[str], data_dir: str, results_dir: str,
             adapter_path: str | None = None, instruction: str = COT_INSTRUCTION,
             generate_fn=None, n: int = 1, temperature: float = 0.0, limit: int | None = None,
             gpu_name: str = "", notes: str = "") -> dict:
    """Greedy (n=1, temperature=0) by default. For Pass@k / Maj@k use e.g. n=8, temperature=0.7."""
    from vllm import SamplingParams
    lora_request = None
    if adapter_path:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest(run_name, abs(hash(adapter_path)) % 10**6 + 1, adapter_path)
    generate_fn = generate_fn or _default_generate

    out_dir = os.path.join(results_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    all_metrics, t_total = {}, 0.0

    for split in splits:
        rows = load_split(data_dir, split)[:limit] if limit else load_split(data_dir, split)
        dataset = "gsm8k" if split.startswith("gsm8k") else "math500"
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0 if temperature == 0 else 0.95,
                            max_tokens=MAX_TOKENS[dataset], seed=0)
        prompts = [build_prompt(tokenizer, r["question"], instruction) for r in rows]

        t0 = time.time()
        responses = generate_fn(llm, prompts, sp, lora_request)
        elapsed = time.time() - t0
        t_total += elapsed

        n_correct, n_maj, n_pass, flat = 0, 0, 0, []
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w") as f:
            for r, resp in zip(rows, responses):
                corr = [is_correct(x, r["answer"], dataset) for x in resp]
                preds = [extract_answer(x) for x in resp]
                n_correct += corr[0]
                n_pass += any(corr)
                votes = Counter(p for p in preds if p is not None)
                if votes:
                    maj = votes.most_common(1)[0][0]
                    n_maj += is_correct(f"\\boxed{{{maj}}}", r["answer"], dataset)
                flat.extend(resp)
                f.write(json.dumps({**{k: r[k] for k in ("id", "question", "answer")},
                                    "responses": resp, "preds": preds, "correct": corr},
                                   ensure_ascii=False) + "\n")

        m = {"n": len(rows), "accuracy": n_correct / len(rows),
             "no_box_rate": sum(p is None for p in [extract_answer(x) for x in flat]) / len(flat),
             "avg_response_chars": sum(map(len, flat)) / len(flat),
             "seconds": round(elapsed, 1)}
        if n > 1:
            m[f"maj@{n}"] = n_maj / len(rows)
            m[f"pass@{n}"] = n_pass / len(rows)
        if "<code>" in instruction or generate_fn is not _default_generate:
            m.update(_tool_stats(flat))
        all_metrics[split] = m
        print(f"[{run_name}] {split}: acc={m['accuracy']:.4f}  ({elapsed/60:.1f} min)")

        summary = os.path.join(results_dir, "summary.csv")
        new = not os.path.exists(summary)
        with open(summary, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run", "split", "n", "accuracy", "maj@k", "pass@k", "tool_call_rate",
                            "exec_success_rate", "minutes", "gpu", "time"])
            w.writerow([run_name, split, m["n"], round(m["accuracy"], 4), m.get(f"maj@{n}", ""),
                        m.get(f"pass@{n}", ""), m.get("tool_call_rate", ""),
                        m.get("exec_success_rate", ""), round(elapsed / 60, 1), gpu_name,
                        time.strftime("%Y-%m-%d %H:%M")])

    json.dump(all_metrics, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    json.dump({"run": run_name, "model": MODEL_NAME, "adapter": adapter_path, "splits": splits,
               "n": n, "temperature": temperature, "max_tokens": MAX_TOKENS,
               "instruction": instruction, "gpu": gpu_name,
               "gpu_hours": round(t_total / 3600, 3), "notes": notes},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    return all_metrics
