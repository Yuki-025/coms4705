# Learning When to Compute? Tool-Integrated GRPO for a 1.5B Language Model

Columbia COMS 4705 (Fall 2026) final project — Lanqi Zhang, Yiguo Yu, Yonghan Meng.
TA mentor: Rishika Mamidibathula.

We train **Qwen2.5-1.5B-Instruct** with **GRPO + LoRA** on GSM8K and MATH (levels 1–3) and compare three systems that differ only in the rollout:

1. **Text-only GRPO** — chain-of-thought reasoning, binary correctness reward.
2. **Tool-integrated GRPO** — the model may write a ` ```python ` block; generation pauses at ` ```output `, the code runs in a stateful sandbox, its real output is appended, and interpreter tokens are excluded from the loss.
3. **Cold start + tool GRPO** — LoRA SFT on 306 verified tool-use traces, then tool-integrated GRPO.

**Main finding:** text-only GRPO improves the base model by +5.0 (GSM8K test) and +3.5 (MATH-500) points. Tool-integrated GRPO matches it but does not beat it, and RL steadily removes tool use; at this scale and difficulty, almost all errors are problem-setup errors that a calculator cannot fix.

| System (mean of 2 seeds where available) | GSM8K test | MATH-500 |
|---|---|---|
| Base model, CoT prompt | 72.3 | 54.0 |
| Text-only GRPO | 77.3 | 57.5 |
| Tool GRPO, no cold start (seed 0) | 75.1 | 57.2 |
| Cold start + tool GRPO | 76.2 | 59.0 |

Training logs, per-question evaluation outputs and analysis files:
https://drive.google.com/drive/folders/1H77muP_hw6S3txQJ7NW9cThxzhNINdE3

## Repository layout

```
src/
  data.py            GSM8K / MATH-500 splits (500-question GSM8K dev, seed 0) and the CoT prompt
  math_train.py      MATH train split, levels 1-3, deduplicated against MATH-500
  verifier.py        answer checking: last \boxed{}; numeric match (GSM8K), math-verify (MATH)
  text_grpo.py       text-only GRPO: log-probs, group advantages, clipped update, LoRA sync to vLLM
  tool_grpo.py       tool-integrated GRPO: batched multi-turn vLLM rollout, stateful sandbox,
                     masked GRPO update, tool prompts, evaluation hook
  evaluate.py        greedy evaluation with vLLM (or Hugging Face on older GPUs), summary.csv
  error_analysis.py  classifies wrong GSM8K answers (no box / arithmetic slip / setup error)
  sandbox.py, rollout.py, tool_prompts.py
                     first tool-use prototype (Hugging Face generation, token-level loss masks,
                     stop-on-code), kept for reference; test_sandbox.py and
                     test_rollout_docker.py are its quick checks
scripts/
  train_grpo.py      command-line training (text or tool mode, optional cold-start LoRA, resumable)
  cold_start.py      cold start: collect verified tool traces (gen), then LoRA SFT (sft)
  run_eval.py        pick the best checkpoint on GSM8K dev, evaluate on GSM8K test and MATH-500,
                     report strict / lenient accuracy and tool statistics
  pilot_tool.py      base-model pilot comparing tool prompts
  analyze.py         training-curve figure and tool-usage tables (CPU only)
notebooks/
  text_grpo_train.ipynb   Colab notebook for the milestone text-only GRPO run (GSM8K only)
  yiguo_eval.ipynb        Colab notebook for the milestone evaluations
tests/               unit tests for the verifier, sandbox and rollout prototype
docker_sandbox/      Dockerfile for running the sandbox in a container (prototype)
results/cold_start/  summary of the 50-problem cold-start pilot (the traces themselves are data
                     and are not part of the code submission)
requirements.txt     Python dependencies
```

## Setup

We ran everything on one NVIDIA L4 (24 GB) — a GCP `g2-standard-8` VM with the Deep Learning VM image (Ubuntu 24.04, CUDA 12.9). Colab with an L4 or A100 also works for the notebooks.

```bash
sudo apt install -y python3-venv python3-dev build-essential   # vLLM/Triton need Python.h
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -U pip
pip install vllm peft math-verify datasets pandas matplotlib   # or: pip install -r requirements.txt
git clone https://github.com/Yuki-025/coms4705.git && cd coms4705
```

All scripts take `--root`, a folder that will hold `data/`, `checkpoints/<run>/` and `results/<run>/`. Data splits are created on first use.

## Reproducing the experiments

```bash
R=~/coms4705-project

# 1) Text-only GRPO on the GSM8K + MATH L1-3 mix (100 steps, ~2.1 GPU-hours on an L4)
python scripts/train_grpo.py --root $R --run_name text_grpo_mix_s0 --mode text --seed 0

# 2) Tool-integrated GRPO without cold start (~2.5 GPU-hours)
python scripts/train_grpo.py --root $R --run_name tool_grpo_mix_s0 --mode tool \
    --instruction optional_fewshot --seed 0

# 3) Cold start: collect traces, SFT, then tool GRPO from the SFT LoRA (~3 GPU-hours)
python scripts/cold_start.py gen --root $R --train_instruction optional_fewshot
python scripts/cold_start.py sft --root $R
python scripts/train_grpo.py --root $R --run_name tool_grpo_sft_mix_s0 --mode tool \
    --instruction optional_fewshot --seed 0 --init_adapter $R/checkpoints/sft_tool/final

# Evaluation (best checkpoint on GSM8K dev -> GSM8K test + MATH-500)
python scripts/run_eval.py --root $R --name base_cot --base
python scripts/run_eval.py --root $R --name base_tool --mode tool --instruction optional_fewshot --base
python scripts/run_eval.py --root $R --name text_grpo_mix_s0 --ckpt_dir $R/checkpoints/text_grpo_mix_s0
python scripts/run_eval.py --root $R --name tool_grpo_sft_mix_s0 --mode tool \
    --instruction optional_fewshot --ckpt_dir $R/checkpoints/tool_grpo_sft_mix_s0

# Figures and tool-usage tables (CPU)
python scripts/analyze.py --root $R
```

Use `--seed 1` for the second seed. Training saves `latest/` every 5 steps; re-running the same command resumes from it. All results are appended to `results/final_table.csv`.

Hyperparameters (defaults in `scripts/train_grpo.py`): 32 questions × 8 samples per step, temperature 1.0, lr 5e-5, clip 0.2, no KL, LoRA r=16 / α=32 on all attention and MLP projections, 1,024 response tokens (tool output included), at most 4 tool calls.

## Notes

- **The sandbox is not a security boundary.** Model-written code runs in a separate `python -I` process with a 5 s timeout and a 2 GB memory cap. Run it only on a throwaway VM or Colab, never on a personal machine.
- On a long-running Ubuntu VM, disable unattended upgrades before training (`sudo systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer`): an automatic upgrade restarted our user session and killed a run overnight.
- Third-party code: PyTorch, Hugging Face Transformers, PEFT, vLLM and math-verify are used as libraries without modification.
