"""Tool-integrated GRPO: the model may write a ```python code block followed by ```output
(the tool format Qwen2.5 was trained with); generation stops there, we run the code and
append its real output, then let the model continue. The older <code>...</code> format is
also accepted (output returned in <interpreter>...</interpreter>). Interpreter tokens are
part of the context but get loss_mask = 0, so the policy is only trained on tokens it
generated itself. Code runs statefully within one response: earlier successful blocks are
re-run silently first, so variables carry over (like a notebook).

Reuses the text-only pieces from src/text_grpo.py (log-probs, advantages, LoRA sync,
gold answers, shared reward), so the two runs differ only in the rollout.

Usage:
    from src import tool_grpo as tool
    rollouts = tool.tool_rollout(llm, tok, prompts, lora_req)     # list of dicts
"""
import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

from .data import build_prompt
from .text_grpo import (compute_advantages, compute_logprobs, dataset_of, gold_answer,
                        has_boxed, reward)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_TOOL_DESCRIPTION = (
    "You can run Python code: write it in a ```python code block, then write ```output on "
    "the next line and stop. The code will be executed and its printed output will be shown "
    "to you. Variables persist between code blocks. "
)

_EXAMPLE = r"""

Example:
Question: A store sells pens for $1.25 each. How much do 36 pens cost?
Solution: Each pen costs $1.25, so 36 pens cost 36 * 1.25 dollars.
```python
print(36 * 1.25)
```
```output
45.0
```
So 36 pens cost $45. The answer is \boxed{45}."""

TOOL_INSTRUCTIONS = {
    # The model decides whether to use Python ("learning when to compute").
    "optional": ("Solve the following math problem step by step. " + _TOOL_DESCRIPTION +
                 "Use it when a calculation is error-prone. "
                 "Put your final answer within \\boxed{}."),
    # Same, plus one worked example showing the format.
    "optional_fewshot": ("Solve the following math problem step by step. " + _TOOL_DESCRIPTION +
                         "Use it when a calculation is error-prone. "
                         "Put your final answer within \\boxed{}." + _EXAMPLE),
    # Always compute with Python (used to collect cold-start traces).
    "forced_fewshot": ("Solve the following math problem step by step. " + _TOOL_DESCRIPTION +
                       "Always use Python to carry out the calculations. "
                       "Put your final answer within \\boxed{}." + _EXAMPLE),
    # The tool-integrated reasoning instruction used by Qwen2.5-Math.
    "qwen_tir": ("Please integrate natural language reasoning with programs to solve the problem, "
                 "and put your final answer within \\boxed{}."),
}

CODE_OPEN, CODE_CLOSE = "<code>", "</code>"
OUTPUT_FENCE = "```output"
STOP_STRINGS = [CODE_CLOSE, OUTPUT_FENCE]


# ---------------------------------------------------------------------------
# Code execution
# ---------------------------------------------------------------------------

# Prepended to every program: cap memory at 2 GB so a runaway program cannot take down the VM.
_LIMITS = "import resource as _rs\n_rs.setrlimit(_rs.RLIMIT_AS, (2 << 30, 2 << 30))\n"


def _autoprint(code):
    """Like a notebook: if the last statement is a bare expression (e.g. `total`), print it."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code                                    # let Python report the syntax error
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        value = tree.body[-1].value
        is_print = isinstance(value, ast.Call) and getattr(value.func, "id", None) == "print"
        if not is_print:
            tree.body[-1] = ast.Expr(ast.Call(func=ast.Name("print", ast.Load()), args=[value], keywords=[]))
            return ast.unparse(ast.fix_missing_locations(tree))
    return code


def run_python(code, history=(), timeout=5.0):
    """Run model-written code in a separate, isolated (-I) Python process with a time and
    memory limit, inside an empty temp folder. `history` = earlier successful blocks of the
    same response; they are re-run first with output silenced, so variables persist.
    Returns {"ok": bool, "output": str}.
    Not a security sandbox: only run this on a throwaway VM / Colab, never on your laptop."""
    prefix = _LIMITS
    if history:
        prefix += ("import sys as _sys, os as _os\n_real_stdout = _sys.stdout\n"
                   "_sys.stdout = open(_os.devnull, 'w')\n"
                   + "\n".join(history) + "\n_sys.stdout = _real_stdout\n")
    n_prefix = prefix.count("\n")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", prefix + _autoprint(code)], cwd=tmp,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "output": f"TimeoutError: execution exceeded {timeout:.0f} seconds"}
    if r.returncode == 0:
        out = r.stdout.strip()
        if not out:
            out = "(no output; use print() to see results)"
        return {"ok": True, "output": out[:600]}
    # Keep only the end of the traceback, with line numbers relative to the model's own block.
    err = re.sub(r'line (\d+)', lambda m: f"line {max(1, int(m.group(1)) - n_prefix)}", r.stderr.strip())
    return {"ok": False, "output": err[-400:]}


def extract_code(segment_text):
    """Code inside the last <code>...</code> of a generated segment, or None.
    Markdown fences inside the block (```python ... ```) are removed."""
    end = segment_text.rfind(CODE_CLOSE)
    start = segment_text.rfind(CODE_OPEN, 0, end if end >= 0 else None)
    if start < 0 or end < 0 or end < start:
        return None
    code = segment_text[start + len(CODE_OPEN):end]
    code = re.sub(r"^\s*```[a-zA-Z]*\s*\n|\n\s*```\s*$", "", code.strip("\n"))
    return code.strip("\n") or None


def extract_fenced_code(segment_text):
    """Code of the last ```python block before the trailing ```output, or None."""
    end = segment_text.rfind(OUTPUT_FENCE)
    body = segment_text[:end] if end >= 0 else segment_text
    blocks = re.findall(r"```(?:python|py)[^\n]*\n(.*?)```", body, flags=re.DOTALL)
    code = blocks[-1].strip("\n") if blocks else ""
    return code or None


def interpreter_text(result, fmt):
    """Text appended after the model's tool call. fmt: 'fenced' (after ```output) or 'xml'."""
    if fmt == "fenced":
        return f"\n{result['output']}\n```\n"
    return f"\n<interpreter>\n{result['output']}\n</interpreter>\n"


def strip_interpreter(text):
    """Remove tool outputs (used to check that the final answer was written by the model)."""
    text = re.sub(r"<interpreter>.*?</interpreter>", "", text, flags=re.DOTALL)
    return re.sub(r"```output.*?```", "", text, flags=re.DOTALL)


# ---------------------------------------------------------------------------
# Multi-turn rollout with vLLM
# ---------------------------------------------------------------------------

def tool_rollout(llm, tok, prompts, lora_req=None, *, temperature=1.0, top_p=1.0,
                 max_tokens=1024, max_tool_calls=4, use_tool=True, n_workers=16):
    """Generate one response per prompt, letting the model call Python.

    All prompts advance together: each round generates (batched) until every active
    sequence either stops at </code>, ends, or runs out of budget; then all pending code
    blocks run in parallel, their outputs are appended, and the next round continues.
    `max_tokens` is the TOTAL response budget, interpreter tokens included.

    Returns a list of dicts (same order as prompts) with:
        text, prompt_ids, response_ids, loss_mask (1 = model token, 0 = interpreter token),
        n_tool_calls, n_tool_ok, finish_reason ("stop" or "length")
    """
    prompt_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    states = [{"prompt_ids": list(p), "resp": [], "mask": [], "calls": 0, "ok": 0, "history": [],
               "finish": "length", "done": False} for p in prompt_ids]
    max_rounds = max_tool_calls + 2 if use_tool else 1
    pool = ThreadPoolExecutor(max_workers=n_workers)

    for rnd in range(max_rounds):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        reqs, params = [], []
        for s in active:
            remaining = max_tokens - len(s["resp"])
            if remaining <= 0:
                s["done"] = True
                continue
            allow_tool = use_tool and s["calls"] < max_tool_calls and rnd < max_rounds - 1
            params.append(SamplingParams(
                n=1, temperature=temperature, top_p=top_p, max_tokens=remaining,
                stop=STOP_STRINGS if allow_tool else None, include_stop_str_in_output=True))
            reqs.append(s)
        if not reqs:
            break
        outs = llm.generate([TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["resp"]) for s in reqs],
                            params, lora_request=lora_req, use_tqdm=False)

        pending = []                                    # (state, code, format) to execute
        for s, out in zip(reqs, outs):
            o = out.outputs[0]
            ids = list(o.token_ids)
            s["resp"] += ids
            s["mask"] += [1] * len(ids)
            if o.finish_reason == "length" or len(s["resp"]) >= max_tokens:
                s["finish"], s["done"] = "length", True
            elif o.finish_reason == "stop" and o.stop_reason in STOP_STRINGS:
                seg = tok.decode(ids, skip_special_tokens=True)
                if o.stop_reason == OUTPUT_FENCE:
                    code, fmt = extract_fenced_code(seg), "fenced"
                else:
                    code, fmt = extract_code(seg), "xml"
                if code is not None:
                    pending.append((s, code, fmt))
                # a stray ```output or </code> without code: just let the model keep going
            else:                                       # EOS: the answer is finished
                s["finish"], s["done"] = "stop", True

        results = list(pool.map(lambda p: run_python(p[1], p[0]["history"]), pending))
        for (s, code, fmt), res in zip(pending, results):
            s["calls"] += 1
            s["ok"] += int(res["ok"])
            if res["ok"]:
                s["history"].append(code)
            tool_ids = tok(interpreter_text(res, fmt), add_special_tokens=False)["input_ids"]
            if len(s["resp"]) + len(tool_ids) >= max_tokens:      # no room for the output
                s["finish"], s["done"] = "length", True
                continue
            s["resp"] += tool_ids
            s["mask"] += [0] * len(tool_ids)
    pool.shutdown()

    return [{"text": tok.decode(s["resp"], skip_special_tokens=True),
             "prompt_ids": s["prompt_ids"], "response_ids": s["resp"], "loss_mask": s["mask"],
             "n_tool_calls": s["calls"], "n_tool_ok": s["ok"], "finish_reason": s["finish"]}
            for s in states]


# ---------------------------------------------------------------------------
# GRPO update with a per-token loss mask
# ---------------------------------------------------------------------------

def grpo_update_masked(model, optimizer, prompt_ids_list, resp_ids_list, loss_masks, advantages,
                       pad_id, clip_eps=0.2, micro_batch=4, normalizer=None, max_grad_norm=1.0):
    """Same as text_grpo.grpo_update (beta = 0), but tokens with loss_mask 0 (interpreter
    output) do not contribute to the loss. Each response is averaged over its own model tokens."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    N = len(resp_ids_list)
    norm = normalizer if normalizer is not None else N

    with torch.no_grad():
        old_logps, _ = compute_logprobs(model, prompt_ids_list, resp_ids_list, pad_id, micro_batch)

    L_all = old_logps.shape[1]
    lm = torch.zeros(N, L_all, device="cuda")
    for i, m in enumerate(loss_masks):
        lm[i, :len(m)] = torch.tensor(m, dtype=torch.float32, device="cuda")

    optimizer.zero_grad()
    total_loss = 0.0
    for s in range(0, N, micro_batch):
        sl = slice(s, min(s + micro_batch, N))
        new_logps, m = compute_logprobs(model, prompt_ids_list[sl], resp_ids_list[sl], pad_id, micro_batch)
        L = m.shape[1]
        m = m * lm[sl, :L]                                          # drop interpreter tokens
        A = advantages[sl].unsqueeze(1)
        ratio = torch.exp(new_logps - old_logps[sl, :L])
        per_token = -torch.min(ratio * A, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * A)
        per_seq = (per_token * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        loss = per_seq.sum() / norm
        loss.backward()
        total_loss += loss.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_grad_norm)
    optimizer.step()
    return total_loss, grad_norm.item()


# ---------------------------------------------------------------------------
# One training step
# ---------------------------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def train_step(model, optimizer, llm, tok, syncer, sample_fn, lora_req, *, instruction,
               n_questions=32, group_size=8, max_tokens=1024, temperature=1.0,
               max_tool_calls=4, micro_batch=4):
    """sample -> tool rollouts -> score -> advantages -> masked update -> sync LoRA.
    Returns (new_lora_req, stats dict)."""
    t0 = time.time()
    batch = sample_fn(n_questions)
    prompts = [build_prompt(tok, ex["question"], instruction) for ex in batch for _ in range(group_size)]
    golds = [gold_answer(ex) for ex in batch for _ in range(group_size)]
    kinds = [dataset_of(ex) for ex in batch for _ in range(group_size)]

    rolls = tool_rollout(llm, tok, prompts, lora_req, temperature=temperature,
                         max_tokens=max_tokens, max_tool_calls=max_tool_calls)
    t_gen = time.time() - t0

    rewards = [reward(r["text"], g, k) for r, g, k in zip(rolls, golds, kinds)]
    adv = compute_advantages(rewards, group_size)
    keep = (adv != 0).nonzero().squeeze(1).tolist()

    t1 = time.time()
    loss, gnorm = 0.0, 0.0
    if keep:
        loss, gnorm = grpo_update_masked(
            model, optimizer,
            [rolls[i]["prompt_ids"] for i in keep], [rolls[i]["response_ids"] for i in keep],
            [rolls[i]["loss_mask"] for i in keep], adv[keep],
            pad_id=tok.pad_token_id, micro_batch=micro_batch, normalizer=len(rewards))
    t_train = time.time() - t1

    new_lora_req = syncer.sync(model)

    used = [r["n_tool_calls"] > 0 for r in rolls]
    n_calls = sum(r["n_tool_calls"] for r in rolls)
    r = torch.tensor(rewards).view(-1, group_size)
    stats = {
        "reward_mean": _mean(rewards),
        "reward_gsm8k": _mean([x for x, k in zip(rewards, kinds) if k == "gsm8k"]),
        "reward_math": _mean([x for x, k in zip(rewards, kinds) if k == "math"]),
        "boxed_rate": _mean([has_boxed(strip_interpreter(x["text"])) for x in rolls]),
        "tool_call_rate": _mean(used),                                   # responses with >= 1 call
        "tool_calls_mean": n_calls / len(rolls),
        "exec_ok_rate": sum(x["n_tool_ok"] for x in rolls) / n_calls if n_calls else float("nan"),
        "acc_with_tool": _mean([x for x, u in zip(rewards, used) if u]),
        "acc_without_tool": _mean([x for x, u in zip(rewards, used) if not u]),
        "resp_len_mean": _mean([len(x["response_ids"]) for x in rolls]),
        "model_tokens_mean": _mean([sum(x["loss_mask"]) for x in rolls]),
        "frac_truncated": _mean([x["finish_reason"] == "length" for x in rolls]),
        "frac_groups_all_correct": (r.min(dim=1).values == 1).float().mean().item(),
        "frac_groups_all_wrong": (r.max(dim=1).values == 0).float().mean().item(),
        "n_trained": len(keep),
        "loss": loss,
        "grad_norm": gnorm,
        "time_gen": t_gen,
        "time_train": t_train,
        "time_total": time.time() - t0,
    }
    return new_lora_req, stats


# ---------------------------------------------------------------------------
# Evaluation hook for src/evaluate.py
# ---------------------------------------------------------------------------

def make_eval_generate_fn(tok, max_tool_calls=4):
    """generate_fn for src.evaluate.evaluate(..., instruction=TOOL_INSTRUCTIONS[...]).
    Signature: (llm, prompts, sampling_params, lora_request) -> list[list[str]]."""
    def generate_fn(llm, prompts, sp, lora_request=None):
        rep = [p for p in prompts for _ in range(sp.n)]
        rolls = tool_rollout(llm, tok, rep, lora_request, temperature=sp.temperature,
                             top_p=sp.top_p, max_tokens=sp.max_tokens, max_tool_calls=max_tool_calls)
        return [[r["text"] for r in rolls[i * sp.n:(i + 1) * sp.n]] for i in range(len(prompts))]
    return generate_fn
