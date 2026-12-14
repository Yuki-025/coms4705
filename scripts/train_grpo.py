"""GRPO training from the command line (for a GCP VM; no Colab/Drive needed).

Same training logic and checkpoint layout as notebooks/text_grpo_train.ipynb:
    <root>/checkpoints/<run_name>/{latest, step_25, step_50, ...}
    <root>/results/<run_name>/{config.json, train_log.csv}

Examples (GSM8K + MATH levels 1-3 mix, seed 0):
    python scripts/train_grpo.py --root ~/coms4705-project --run_name text_grpo_mix_s0 --mode text
    python scripts/train_grpo.py --root ~/coms4705-project --run_name tool_grpo_mix_s0 --mode tool
    # cold start: start from an SFT LoRA instead of a zero LoRA
    python scripts/train_grpo.py ... --mode tool --init_adapter ~/coms4705-project/checkpoints/sft/final

If the run is interrupted, run the exact same command again: it resumes from latest/.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

TEXT_KEYS = ["reward_mean", "reward_gsm8k", "reward_math", "boxed_rate", "resp_len_mean",
             "frac_truncated", "frac_groups_all_correct", "frac_groups_all_wrong", "n_trained",
             "loss", "grad_norm", "time_gen", "time_train", "time_total"]
TOOL_KEYS = TEXT_KEYS[:4] + ["tool_call_rate", "tool_calls_mean", "exec_ok_rate", "acc_with_tool",
                             "acc_without_tool", "model_tokens_mean"] + TEXT_KEYS[4:]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder with data/, checkpoints/, results/")
    p.add_argument("--run_name", required=True)
    p.add_argument("--mode", choices=["text", "tool"], default="text")
    p.add_argument("--instruction", default="optional", help="tool mode: key of tool_grpo.TOOL_INSTRUCTIONS")
    p.add_argument("--max_tool_calls", type=int, default=4)
    p.add_argument("--init_adapter", default=None, help="LoRA folder to start from (cold start)")
    p.add_argument("--data", choices=["gsm8k", "mix"], default="mix")
    p.add_argument("--math_frac", type=float, default=0.5, help="share of MATH questions per batch (mix only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=100)
    p.add_argument("--n_questions", type=int, default=32)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta_kl", type=float, default=0.0)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--ckpt_every", type=int, default=25)
    p.add_argument("--gpu_mem", type=float, default=0.4, help="vLLM gpu_memory_utilization")
    return p.parse_args()


def main():
    args = parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    from src import text_grpo as tg
    if args.mode == "tool":
        from src import tool_grpo
    from src.data import load_split, prepare_all
    from src.math_train import OUT_NAME as MATH_TRAIN, prepare_math_train

    root = os.path.expanduser(args.root)
    data_dir = f"{root}/data"
    ckpt_dir = f"{root}/checkpoints/{args.run_name}"
    result_dir = f"{root}/results/{args.run_name}"
    latest_dir = f"{ckpt_dir}/latest"
    log_path = f"{result_dir}/train_log.csv"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # ---- Data (created once; same split as everyone else: seed 0, 500 dev) ----
    if not os.path.exists(f"{data_dir}/gsm8k_train.jsonl"):
        print(prepare_all(data_dir))
    gsm = load_split(data_dir, "gsm8k_train")
    math_rows = []
    if args.data == "mix":
        if not os.path.exists(f"{data_dir}/{MATH_TRAIN}.jsonl"):
            prepare_math_train(data_dir)
        math_rows = load_split(data_dir, MATH_TRAIN)
    print(f"GSM8K train: {len(gsm)} | MATH L1-3 train: {len(math_rows)}")

    def sample_fn(n):
        """Mixed batch: round(n * math_frac) MATH questions, the rest GSM8K (uses global random)."""
        k = round(n * args.math_frac) if math_rows else 0
        return random.sample(gsm, n - k) + random.sample(math_rows, k)

    # ---- Config (saved for the report) ----
    config = {**vars(args), "model": tg.MODEL, "lora_targets": tg.LORA_TARGETS,
              "prompt": ("src/data.py build_prompt (COT_INSTRUCTION)" if args.mode == "text" else
                         f"build_prompt with tool_grpo.TOOL_INSTRUCTIONS['{args.instruction}']"),
              "reward": "src/verifier.py reward, strict (last \\boxed{}), per-question dataset",
              "gsm8k_train_size": len(gsm), "math_train_size": len(math_rows)}
    with open(f"{result_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ---- Seeds (before LoRA init, so the seed also changes the LoRA initialization) ----
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- vLLM first, then the training model ----
    tok = AutoTokenizer.from_pretrained(tg.MODEL)
    llm = LLM(model=tg.MODEL, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=2048, enable_lora=True, max_lora_rank=args.lora_r, seed=args.seed)

    model = AutoModelForCausalLM.from_pretrained(tg.MODEL, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
        task_type="CAUSAL_LM", target_modules=tg.LORA_TARGETS))
    model.print_trainable_parameters()
    if args.init_adapter:                       # cold start: begin from the SFT LoRA
        set_peft_model_state_dict(model, load_file(f"{os.path.expanduser(args.init_adapter)}/adapter_model.safetensors"))
        print(f"Initialized LoRA from {args.init_adapter}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    syncer = tg.LoraSyncer(f"/tmp/lora_sync_{args.run_name}")
    lora_req = syncer.sync(model) if args.init_adapter else None

    STAT_KEYS = TOOL_KEYS if args.mode == "tool" else TEXT_KEYS
    fields = ["step"] + STAT_KEYS + ["gpu_hours"]

    def save_checkpoint(folder, step, gpu_hours):
        os.makedirs(folder, exist_ok=True)
        model.save_pretrained(folder)
        torch.save({"step": step, "gpu_hours": gpu_hours, "optimizer": optimizer.state_dict(),
                    "py_random": random.getstate(), "torch_rng": torch.get_rng_state()},
                   f"{folder}/training_state.pt")

    def load_checkpoint(folder):
        set_peft_model_state_dict(model, load_file(f"{folder}/adapter_model.safetensors"))
        state = torch.load(f"{folder}/training_state.pt", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["py_random"])
        torch.set_rng_state(state["torch_rng"])
        return state["step"], state["gpu_hours"]

    # ---- Resume if a previous run was interrupted ----
    start_step, gpu_hours = 0, 0.0
    if os.path.exists(f"{latest_dir}/training_state.pt"):
        start_step, gpu_hours = load_checkpoint(latest_dir)
        lora_req = syncer.sync(model)
        with open(log_path) as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= start_step]
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"Resumed from step {start_step} ({gpu_hours:.2f} GPU-hours so far)")
    else:
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
        print("Starting a new run")

    # ---- Training loop ----
    for step in range(start_step + 1, args.total_steps + 1):
        if args.mode == "text":
            lora_req, s = tg.train_step(
                model, optimizer, llm, tok, syncer, gsm, lora_req,
                n_questions=args.n_questions, group_size=args.group_size,
                max_tokens=args.max_tokens, temperature=args.temperature,
                beta=args.beta_kl, micro_batch=args.micro_batch, sample_fn=sample_fn)
        else:
            lora_req, s = tool_grpo.train_step(
                model, optimizer, llm, tok, syncer, sample_fn, lora_req,
                instruction=tool_grpo.TOOL_INSTRUCTIONS[args.instruction],
                n_questions=args.n_questions, group_size=args.group_size,
                max_tokens=args.max_tokens, temperature=args.temperature,
                max_tool_calls=args.max_tool_calls, micro_batch=args.micro_batch)
        gpu_hours += s["time_total"] / 3600

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(
                {"step": step, **{k: s[k] for k in STAT_KEYS}, "gpu_hours": gpu_hours})

        print(f"step {step:3d} | reward {s['reward_mean']:.3f} (gsm {s['reward_gsm8k']:.2f}, "
              f"math {s['reward_math']:.2f}) | boxed {s['boxed_rate']:.3f} | len {s['resp_len_mean']:.0f} | "
              f"trunc {s['frac_truncated']:.3f} | gnorm {s['grad_norm']:.3f} | "
              + (f"tool {s['tool_call_rate']:.2f} exec_ok {s['exec_ok_rate']:.2f} | " if args.mode == "tool" else "")
              + f"{s['time_total']:.0f}s | {gpu_hours:.2f} GPU-h", flush=True)

        if math.isnan(s["grad_norm"]):
            print("NaN gradient -- stopping.")
            break
        if step % 5 == 0 or step == args.total_steps:
            save_checkpoint(latest_dir, step, gpu_hours)
        if step % args.ckpt_every == 0 or step == args.total_steps:
            save_checkpoint(f"{ckpt_dir}/step_{step}", step, gpu_hours)
            print(f"  saved checkpoint step_{step}", flush=True)

    print(f"Done. Total GPU time: {gpu_hours:.2f} hours")


if __name__ == "__main__":
    main()
