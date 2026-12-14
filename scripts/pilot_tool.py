"""Pilot: does the base model call Python, and with which prompt?

Samples a few TRAINING questions (never dev/test) from GSM8K and MATH levels 1-3, generates
`--samples` responses per question for each prompt variant (temperature 1.0, as in training),
and prints accuracy, tool-call rate and execution success. Takes ~5-10 minutes on an L4.

    python scripts/pilot_tool.py --root ~/coms4705-project
"""
import argparse
import json
import os
import random
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--n_per_dataset", type=int, default=20)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--variants", default="cot,optional,optional_fewshot,forced_fewshot")
    p.add_argument("--max_tokens", type=int, default=1024)
    args = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM

    from src import tool_grpo as T
    from src.data import COT_INSTRUCTION, build_prompt, load_split, prepare_all
    from src.math_train import OUT_NAME as MATH_TRAIN, prepare_math_train
    from src.text_grpo import MODEL, dataset_of, gold_answer, reward

    root = os.path.expanduser(args.root)
    data_dir, out_dir = f"{root}/data", f"{root}/results/pilot_tool"
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(f"{data_dir}/gsm8k_train.jsonl"):
        print(prepare_all(data_dir))
    if not os.path.exists(f"{data_dir}/{MATH_TRAIN}.jsonl"):
        prepare_math_train(data_dir)

    rng = random.Random(1)
    questions = (rng.sample(load_split(data_dir, "gsm8k_train"), args.n_per_dataset)
                 + rng.sample(load_split(data_dir, MATH_TRAIN), args.n_per_dataset))

    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=0)

    summary = []
    for variant in args.variants.split(","):
        instruction = COT_INSTRUCTION if variant == "cot" else T.TOOL_INSTRUCTIONS[variant]
        prompts = [build_prompt(tok, q["question"], instruction) for q in questions for _ in range(args.samples)]
        qs = [q for q in questions for _ in range(args.samples)]
        t0 = time.time()
        rolls = T.tool_rollout(llm, tok, prompts, None, temperature=1.0, max_tokens=args.max_tokens,
                               use_tool=(variant != "cot"))
        secs = time.time() - t0
        rewards = [reward(r["text"], gold_answer(q), dataset_of(q)) for r, q in zip(rolls, qs)]
        used = [r["n_tool_calls"] > 0 for r in rolls]
        calls = sum(r["n_tool_calls"] for r in rolls)

        def acc(kind=None, tool=None):
            xs = [x for x, q, u in zip(rewards, qs, used)
                  if (kind is None or dataset_of(q) == kind) and (tool is None or u == tool)]
            return round(sum(xs) / len(xs), 3) if xs else None

        row = {"variant": variant, "acc": acc(), "acc_gsm8k": acc("gsm8k"), "acc_math": acc("math"),
               "tool_call_rate": round(sum(used) / len(used), 3),
               "exec_ok_rate": round(sum(r["n_tool_ok"] for r in rolls) / calls, 3) if calls else None,
               "acc_with_tool": acc(tool=True), "acc_without_tool": acc(tool=False),
               "mean_len": round(sum(len(r["response_ids"]) for r in rolls) / len(rolls)),
               "truncated": round(sum(r["finish_reason"] == "length" for r in rolls) / len(rolls), 3),
               "seconds": round(secs)}
        summary.append(row)
        print(json.dumps(row), flush=True)

        with open(f"{out_dir}/{variant}.jsonl", "w") as f:
            for r, q, x in zip(rolls, qs, rewards):
                f.write(json.dumps({"id": q["id"], "gold": gold_answer(q), "reward": x,
                                    "n_tool_calls": r["n_tool_calls"], "text": r["text"]}) + "\n")
        example = next((r for r in rolls if r["n_tool_calls"] > 0), None)
        if example:
            print("---- example with a tool call ----\n" + example["text"][:1200] + "\n----", flush=True)

    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSUMMARY")
    for row in summary:
        print(f"{row['variant']:18s} acc {row['acc']} (gsm {row['acc_gsm8k']}, math {row['acc_math']}) | "
              f"tool {row['tool_call_rate']} | exec_ok {row['exec_ok_rate']} | "
              f"with/without tool {row['acc_with_tool']}/{row['acc_without_tool']} | "
              f"len {row['mean_len']} | trunc {row['truncated']} | {row['seconds']}s")


if __name__ == "__main__":
    main()
