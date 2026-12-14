"""Cold start for tool use: collect verified tool traces, then SFT a LoRA on them.

Stage 1 (gen): the base model answers TRAINING questions with the "forced_fewshot" prompt
(always use Python, one worked example). We keep responses that are correct, ended
normally, made >= 1 successful tool call, and wrote the final \\boxed{} themselves; at
most one trace per question. Each kept trace is re-attached to the prompt used later by
tool GRPO (`--train_instruction`, default "optional"), so SFT teaches the tool format
under the same prompt that RL will see.

Stage 2 (sft): LoRA SFT on those traces. Interpreter tokens have loss_mask 0, exactly as
in tool GRPO. The result (checkpoints/sft_tool/final) is evaluated on its own and then
used as --init_adapter for tool GRPO.

    python scripts/cold_start.py gen --root ~/coms4705-project
    python scripts/cold_start.py sft --root ~/coms4705-project

Run the two stages as separate commands, so vLLM's GPU memory is released before SFT.
"""
import argparse
import json
import math
import os
import random
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["gen", "sft"])
    p.add_argument("--root", required=True)
    p.add_argument("--seed", type=int, default=2)
    # gen
    p.add_argument("--n_questions_per_dataset", type=int, default=400)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--max_traces_per_dataset", type=int, default=200)
    p.add_argument("--gen_instruction", default="forced_fewshot")
    p.add_argument("--train_instruction", default="optional")
    p.add_argument("--max_tokens", type=int, default=1024)
    # sft
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    return p.parse_args()


def gen(args, root):
    from transformers import AutoTokenizer
    from vllm import LLM

    from src import tool_grpo as T
    from src.data import build_prompt, load_split, prepare_all
    from src.math_train import OUT_NAME as MATH_TRAIN, prepare_math_train
    from src.text_grpo import MODEL, dataset_of, gold_answer, has_boxed, reward

    data_dir = f"{root}/data"
    if not os.path.exists(f"{data_dir}/gsm8k_train.jsonl"):
        print(prepare_all(data_dir))
    if not os.path.exists(f"{data_dir}/{MATH_TRAIN}.jsonl"):
        prepare_math_train(data_dir)

    rng = random.Random(args.seed)
    questions = (rng.sample(load_split(data_dir, "gsm8k_train"), args.n_questions_per_dataset)
                 + rng.sample(load_split(data_dir, MATH_TRAIN), args.n_questions_per_dataset))

    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=args.seed)

    gen_instr = T.TOOL_INSTRUCTIONS[args.gen_instruction]
    prompts = [build_prompt(tok, q["question"], gen_instr) for q in questions for _ in range(args.samples)]
    qs = [q for q in questions for _ in range(args.samples)]
    t0 = time.time()
    rolls = T.tool_rollout(llm, tok, prompts, None, temperature=0.8, max_tokens=args.max_tokens)
    secs = time.time() - t0

    # Filter: correct, finished, >= 1 successful call, final \boxed{} written by the model.
    best = {}                                              # question id -> shortest good trace
    n_correct = 0
    for r, q in zip(rolls, qs):
        ok = reward(r["text"], gold_answer(q), dataset_of(q)) == 1.0
        n_correct += ok
        if not (ok and r["finish_reason"] == "stop" and r["n_tool_ok"] >= 1
                and has_boxed(T.strip_interpreter(r["text"]))):
            continue
        if q["id"] not in best or len(r["response_ids"]) < len(best[q["id"]][0]["response_ids"]):
            best[q["id"]] = (r, q)

    train_instr = T.TOOL_INSTRUCTIONS[args.train_instruction]
    traces = {"gsm8k": [], "math": []}
    for r, q in best.values():
        kind = dataset_of(q)
        if len(traces[kind]) >= args.max_traces_per_dataset:
            continue
        prompt_ids = tok(build_prompt(tok, q["question"], train_instr), add_special_tokens=False)["input_ids"]
        traces[kind].append({"id": q["id"], "dataset": kind, "prompt_ids": prompt_ids,
                             "response_ids": r["response_ids"], "loss_mask": r["loss_mask"],
                             "n_tool_calls": r["n_tool_calls"], "text": r["text"]})

    out_dir = f"{root}/results/cold_start"
    os.makedirs(out_dir, exist_ok=True)
    rows = traces["gsm8k"] + traces["math"]
    with open(f"{out_dir}/traces.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    stats = {"questions": len(questions), "samples_per_question": args.samples,
             "responses": len(rolls), "correct_rate": round(n_correct / len(rolls), 3),
             "questions_with_good_trace": len(best),
             "traces_kept": {k: len(v) for k, v in traces.items()},
             "gen_instruction": args.gen_instruction, "train_instruction": args.train_instruction,
             "gen_seconds": round(secs), "gpu_hours": round(secs / 3600, 3)}
    with open(f"{out_dir}/gen_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    if rows:
        print("---- example trace ----\n" + rows[0]["text"][:1200])


def sft(args, root):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from src.text_grpo import LORA_TARGETS, MODEL, compute_logprobs

    with open(f"{root}/results/cold_start/traces.jsonl") as f:
        rows = [json.loads(line) for line in f]
    print(f"{len(rows)} traces")
    if not rows:
        raise SystemExit("No traces to train on: run the gen stage first (or with more questions).")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
        task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    from transformers import AutoTokenizer
    pad_id = AutoTokenizer.from_pretrained(MODEL).pad_token_id

    steps_per_epoch = math.ceil(len(rows) / args.batch_size)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(                     # linear warmup (10%) then linear decay
        optimizer, lambda s: min(1.0, (s + 1) / max(1, total // 10)) * max(0.0, (total - s) / total))

    out_dir = f"{root}/checkpoints/sft_tool"
    log_path = f"{root}/results/cold_start/sft_log.csv"
    with open(log_path, "w") as f:
        f.write("step,epoch,loss,lr,seconds\n")

    t_start, step = time.time(), 0
    for epoch in range(args.epochs):
        random.shuffle(rows)
        for b in range(0, len(rows), args.batch_size):
            batch = rows[b:b + args.batch_size]
            n_tok = sum(sum(r["loss_mask"]) for r in batch)          # model tokens in this batch
            optimizer.zero_grad()
            total_loss = 0.0
            for m0 in range(0, len(batch), args.micro_batch):
                mb = batch[m0:m0 + args.micro_batch]
                logps, m = compute_logprobs(model, [r["prompt_ids"] for r in mb],
                                            [r["response_ids"] for r in mb], pad_id, args.micro_batch)
                lm = torch.zeros_like(m)
                for i, r in enumerate(mb):
                    lm[i, :len(r["loss_mask"])] = torch.tensor(r["loss_mask"], dtype=torch.float32, device="cuda")
                loss = -(logps * m * lm).sum() / n_tok              # token-level NLL on model tokens only
                loss.backward()
                total_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            sched.step()
            step += 1
            with open(log_path, "a") as f:
                f.write(f"{step},{epoch},{total_loss:.4f},{sched.get_last_lr()[0]:.2e},{time.time() - t_start:.0f}\n")
            if step % 5 == 0 or step == total:
                print(f"step {step}/{total} | epoch {epoch} | loss {total_loss:.4f} | "
                      f"{time.time() - t_start:.0f}s", flush=True)

    model.save_pretrained(f"{out_dir}/final")
    secs = time.time() - t_start
    with open(f"{root}/results/cold_start/sft_stats.json", "w") as f:
        json.dump({**{k: v for k, v in vars(args).items() if k != "stage"}, "n_traces": len(rows),
                   "steps": step, "sft_seconds": round(secs), "gpu_hours": round(secs / 3600, 3)}, f, indent=2)
    print(f"Saved {out_dir}/final ({secs / 60:.1f} min)")


def main():
    args = parse_args()
    root = os.path.expanduser(args.root)
    gen(args, root) if args.stage == "gen" else sft(args, root)


if __name__ == "__main__":
    main()
