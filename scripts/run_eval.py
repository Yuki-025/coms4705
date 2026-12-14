"""Evaluate one model (base, a single LoRA, or a training run with several checkpoints).

For a training run, every checkpoint (step_25/50/75/100) is scored on GSM8K dev and the best
one is then scored on GSM8K test and MATH-500. Uses src/evaluate.py (greedy decoding), so
numbers are comparable with Yiguo's earlier results. Adds lenient accuracy (last number when
there is no \\boxed{}) so formatting gains can be separated from reasoning gains.

    python scripts/run_eval.py --root ~/coms4705-project --name base_cot --base
    python scripts/run_eval.py --root ~/coms4705-project --name base_tool --base --mode tool
    python scripts/run_eval.py --root ~/coms4705-project --name tool_grpo_mix_s0 --mode tool \\
        --ckpt_dir ~/coms4705-project/checkpoints/tool_grpo_mix_s0
    python scripts/run_eval.py --root ~/coms4705-project --name sft_tool --mode tool \\
        --adapter ~/coms4705-project/checkpoints/sft_tool/final

Writes results/<name>_<checkpoint>/ (per-question outputs, from src/evaluate.py),
results/eval_<name>/summary.json, and appends rows to results/final_table.csv.
"""
import argparse
import csv
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def lenient_accuracy(jsonl_path, dataset, strip):
    """Accuracy when a response without \\boxed{} is scored by its last number."""
    from src.verifier import is_correct
    n = ok = 0
    with open(jsonl_path) as f:
        for line in f:
            r = json.loads(line)
            text = strip(r["responses"][0])
            ok += is_correct(text, r["answer"], dataset, strict=False)
            n += 1
    return ok / n if n else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["text", "tool"], default="text")
    p.add_argument("--instruction", default="optional_fewshot", help="tool mode prompt")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", action="store_true")
    g.add_argument("--adapter")
    g.add_argument("--ckpt_dir")
    p.add_argument("--steps", default="25,50,75,100")
    p.add_argument("--test_splits", default="gsm8k_test,math500")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    args = p.parse_args()

    root = os.path.expanduser(args.root)
    data_dir, results_dir = f"{root}/data", f"{root}/results"
    out_dir = f"{results_dir}/eval_{args.name}"
    if os.path.exists(f"{out_dir}/summary.json"):
        print(f"{args.name}: already evaluated ({out_dir}/summary.json); delete it to redo.")
        return
    os.makedirs(out_dir, exist_ok=True)

    import torch
    from src.data import COT_INSTRUCTION
    from src.evaluate import evaluate, load_llm

    if args.mode == "tool":
        from src import tool_grpo as T
        instruction, strip = T.TOOL_INSTRUCTIONS[args.instruction], T.strip_interpreter
    else:
        instruction, strip = COT_INSTRUCTION, (lambda t: t)

    if args.base:
        candidates = [("base", None)]
    elif args.adapter:
        candidates = [("final", os.path.expanduser(args.adapter))]
    else:
        ckpt_dir = os.path.expanduser(args.ckpt_dir)
        candidates = [(f"step{s}", f"{ckpt_dir}/step_{s}") for s in args.steps.split(",")
                      if os.path.exists(f"{ckpt_dir}/step_{s}/adapter_model.safetensors")]
        if not candidates:
            raise FileNotFoundError(f"no step_*/adapter_model.safetensors under {ckpt_dir}")

    llm, tok = load_llm(enable_lora=True, gpu_memory_utilization=0.85, max_model_len=4096)
    gen_fn = T.make_eval_generate_fn(tok) if args.mode == "tool" else None
    gpu = torch.cuda.get_device_name(0)
    t0 = time.time()

    def run(label, adapter, splits):
        return evaluate(llm, tok, f"{args.name}_{label}", splits, data_dir, results_dir,
                        adapter_path=adapter, instruction=instruction, generate_fn=gen_fn, gpu_name=gpu,
                        limit=args.limit)

    # 1) checkpoint selection on GSM8K dev
    dev, dev_metrics = {}, {}
    for label, adapter in candidates:
        dev_metrics[label] = run(label, adapter, ["gsm8k_dev"])["gsm8k_dev"]
        dev[label] = dev_metrics[label]["accuracy"]
    best = max(dev, key=dev.get)
    best_adapter = dict(candidates)[best]
    print(f"{args.name}: dev accuracy {dev} -> best {best}")

    # 2) final evaluation of the selected checkpoint
    test = run(best, best_adapter, args.test_splits.split(","))

    rows = []
    for split in ["gsm8k_dev"] + args.test_splits.split(","):
        m = test[split] if split in test else dev_metrics[best]
        dataset = "gsm8k" if split.startswith("gsm8k") else "math500"
        lenient = lenient_accuracy(f"{results_dir}/{args.name}_{best}/{split}.jsonl", dataset, strip)
        rows.append({"model": args.name, "checkpoint": best, "split": split, "n": m.get("n"),
                     "strict_acc": round(m.get("accuracy", float("nan")), 4),
                     "lenient_acc": round(lenient, 4),
                     "no_box_rate": round(m.get("no_box_rate", float("nan")), 4),
                     "tool_call_rate": m.get("tool_call_rate", ""),
                     "exec_success_rate": m.get("exec_success_rate", "")})

    summary = {"name": args.name, "mode": args.mode,
               "instruction": args.instruction if args.mode == "tool" else "cot",
               "dev_accuracy_by_checkpoint": dev, "selected": best, "adapter": best_adapter,
               "results": rows, "eval_gpu_hours": round((time.time() - t0) / 3600, 3)}
    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=2)

    table = f"{results_dir}/final_table.csv"
    new = not os.path.exists(table)
    with open(table, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
