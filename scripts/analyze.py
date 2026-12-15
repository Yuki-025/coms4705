"""Figures and tool-usage tables for the final report (CPU only; safe to run while training).

    python scripts/analyze.py --root ~/coms4705-project

Writes to <root>/results/analysis/:
    training_curves.png   reward, tool-call rate, response length, tool vs no-tool accuracy
    tool_usage.csv        per evaluated model and split: tool-call rate, accuracy with / without a call
    tool_usage_math_by_level.csv   the same on MATH-500, by difficulty level
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Training runs to plot: label -> (run folder, colour). Colours are fixed per method.
RUNS = {
    "Text-only GRPO": ("text_grpo_mix_s0", "#257de0"),
    "Tool GRPO (from scratch)": ("tool_grpo_mix_s0", "#f47230"),
    "Cold start + tool GRPO": ("tool_grpo_sft_mix_s0", "#00b894"),
}
# Evaluated tool models: label -> eval name (results/eval_<name>/summary.json).
TOOL_EVALS = {
    "Base, tool prompt": "base_tool",
    "Cold-start SFT": "sft_tool",
    "Cold start + tool GRPO, step 25": "tool_grpo_sft_s0_step25",
    "Tool GRPO (from scratch)": "tool_grpo_mix_s0",
    "Cold start + tool GRPO, step 100": "tool_grpo_sft_mix_s0",
    "Cold start + tool GRPO, step 100 (seed 1)": "tool_grpo_sft_mix_s1",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WINDOW = 10


def used_tool(text):
    return "```output" in text or "<interpreter>" in text


def weighted_ma(values, weights, window=WINDOW):
    """Moving average of a per-step rate, weighted by how many samples each step had."""
    num = (values.fillna(0) * weights).rolling(window, min_periods=1).sum()
    den = weights.rolling(window, min_periods=1).sum()
    return num / den.where(den > 0)


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("training step", fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points",
                fontsize=8, color=INK, va="center")
    ax.plot([x], [y], "o", color=color, markersize=4)


def training_figure(root, out_dir):
    logs = {}
    for label, (run, color) in RUNS.items():
        path = f"{root}/results/{run}/train_log.csv"
        if os.path.exists(path):
            logs[label] = (pd.read_csv(path), color)
    if not logs:
        print("no training logs found")
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    (a, b), (c, d) = axes

    n_tool_lines = 0
    for label, (df, color) in logs.items():
        y = df["reward_mean"].rolling(WINDOW, min_periods=1).mean()
        a.plot(df["step"], y, color=color, linewidth=2, label=label)
        yl = df["resp_len_mean"].rolling(WINDOW, min_periods=1).mean()
        c.plot(df["step"], yl, color=color, linewidth=2, label=label)
        if "tool_call_rate" in df:
            yt = df["tool_call_rate"].rolling(WINDOW, min_periods=1).mean() * 100
            b.plot(df["step"], yt, color=color, linewidth=2, label=label)
            end_label(b, df["step"].iloc[-1], yt.iloc[-1], f"{yt.iloc[-1]:.0f}%", color, dy=8 * n_tool_lines)
            n_tool_lines += 1

    style(a, "(a) Training reward (accuracy on sampled questions)", "reward, 10-step average")
    style(b, "(b) Share of responses that call Python", "tool-call rate (%), 10-step average")
    style(c, "(c) Response length", "tokens, 10-step average")
    b.set_ylim(bottom=0)
    a.legend(fontsize=8, frameon=False, loc="lower right")

    # (d) accuracy with vs without a tool call, cold-start run (weighted by sample counts)
    key = "Cold start + tool GRPO"
    if key in logs:
        df, color = logs[key]
        n_total = 256
        n_tool = df["tool_call_rate"] * n_total
        acc_t = weighted_ma(df["acc_with_tool"], n_tool)
        acc_n = weighted_ma(df["acc_without_tool"], n_total - n_tool)
        keep = n_tool.rolling(WINDOW, min_periods=1).sum() >= 50   # hide the tool line once calls are too rare
        d.plot(df["step"][keep], acc_t[keep] * 100, color=color, linewidth=2, label="with a tool call")
        d.plot(df["step"], acc_n * 100, color=color, linewidth=2, linestyle="--", label="without a tool call")
        d.legend(fontsize=8, frameon=False, loc="best")
    style(d, "(d) Cold start + tool GRPO: accuracy with vs without a call", "accuracy (%), 10-step average")

    fig.suptitle("Qwen2.5-1.5B-Instruct, GRPO on GSM8K + MATH levels 1-3 (seed 0)", fontsize=11, color=INK)
    fig.tight_layout()
    path = f"{out_dir}/training_curves.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


def eval_folder(root, name):
    s = f"{root}/results/eval_{name}/summary.json"
    if not os.path.exists(s):
        return None
    return f"{root}/results/{name}_{json.load(open(s))['selected']}"


def tool_usage_tables(root, out_dir):
    levels = {}
    m500 = f"{root}/data/math500.jsonl"
    if os.path.exists(m500):
        for line in open(m500):
            r = json.loads(line)
            levels[r["id"]] = r.get("level")

    rows, level_rows = [], []
    for label, name in TOOL_EVALS.items():
        folder = eval_folder(root, name)
        if folder is None:
            continue
        for split in ("gsm8k_test", "math500"):
            path = f"{folder}/{split}.jsonl"
            if not os.path.exists(path):
                continue
            recs = [json.loads(line) for line in open(path)]
            used = [used_tool(r["responses"][0]) for r in recs]
            ok = [bool(r["correct"][0]) for r in recs]
            w = [o for o, u in zip(ok, used) if u]
            wo = [o for o, u in zip(ok, used) if not u]
            rows.append({"model": label, "split": split, "n": len(recs),
                         "tool_call_rate": round(sum(used) / len(recs), 3),
                         "n_with_tool": len(w),
                         "acc_with_tool": round(sum(w) / len(w), 3) if w else "",
                         "acc_without_tool": round(sum(wo) / len(wo), 3) if wo else "",
                         "acc_all": round(sum(ok) / len(ok), 3)})
            if split == "math500" and levels:
                for lv in sorted({levels.get(r["id"]) for r in recs} - {None}):
                    idx = [i for i, r in enumerate(recs) if levels.get(r["id"]) == lv]
                    level_rows.append({"model": label, "level": lv, "n": len(idx),
                                       "tool_call_rate": round(sum(used[i] for i in idx) / len(idx), 3),
                                       "acc": round(sum(ok[i] for i in idx) / len(idx), 3)})

    for fname, data in (("tool_usage.csv", rows), ("tool_usage_math_by_level.csv", level_rows)):
        if data:
            with open(f"{out_dir}/{fname}", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                wr.writeheader()
                wr.writerows(data)
            print(f"\n{fname}")
            print(pd.DataFrame(data).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    root = os.path.expanduser(p.parse_args().root)
    out_dir = f"{root}/results/analysis"
    os.makedirs(out_dir, exist_ok=True)
    training_figure(root, out_dir)
    tool_usage_tables(root, out_dir)


if __name__ == "__main__":
    main()
