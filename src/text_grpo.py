"""Text-only GRPO on GSM8K with LoRA (Qwen2.5-1.5B-Instruct).

Usage in Colab:
    import sys; sys.path.insert(0, "/content/coms4705/src")
    from text_grpo import *
"""
import itertools
import random
import re
import time

import torch
from vllm import SamplingParams
from vllm.lora.request import LoRARequest

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",   # attention
                "gate_proj", "up_proj", "down_proj"]      # MLP


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def gold_answer(example):
    """Extract the final answer after '####' and remove commas (e.g. '1,000' -> '1000')."""
    return example["answer"].split("####")[-1].strip().replace(",", "")


def make_prompt(tok, question):
    """Wrap a question in Qwen's chat format, ending where the assistant should start writing."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# Reward (temporary verifier: number inside the last \boxed{} vs. gold)
# ---------------------------------------------------------------------------

def last_boxed(text):
    """Return the content of the LAST \\boxed{...} in text, or None.
    Counts braces so nested ones like \\boxed{\\frac{1}{2}} work."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None  # braces never closed (e.g. response was cut off)


def to_number(s):
    """Turn strings like '1,776', '\\$18', '18 \\text{ dollars}' into a float, or None."""
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}", "", s)          # drop \text{...} (units)
    s = s.replace(",", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def reward(response, gold):
    """1.0 if the boxed answer equals the gold answer, else 0.0 (no box -> 0)."""
    pred = to_number(last_boxed(response))
    if pred is None:
        return 0.0
    return 1.0 if abs(pred - float(gold)) < 1e-6 else 0.0


def has_boxed(response):
    """Whether the response contains a complete \\boxed{...}."""
    return last_boxed(response) is not None


# ---------------------------------------------------------------------------
# GRPO pieces
# ---------------------------------------------------------------------------

def compute_logprobs(model, prompt_ids_list, response_ids_list, pad_id, micro_batch=4):
    """For each (prompt, response) pair, return the log-prob of every response token.

    Returns:
        logps: [N, L] tensor, L = longest response; padded positions are 0
        mask:  [N, L] tensor, 1 for real response tokens, 0 for padding
    """
    N = len(response_ids_list)
    L = max(len(r) for r in response_ids_list)
    all_logps = torch.zeros(N, L, device="cuda")
    mask = torch.zeros(N, L, device="cuda")

    for start in range(0, N, micro_batch):
        idx = range(start, min(start + micro_batch, N))
        seqs = [prompt_ids_list[i] + response_ids_list[i] for i in idx]
        T = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), T), pad_id, device="cuda")
        attn = torch.zeros((len(seqs), T), device="cuda", dtype=torch.long)
        for b, s in enumerate(seqs):                       # right-pad each sequence
            input_ids[b, :len(s)] = torch.tensor(s, device="cuda")
            attn[b, :len(s)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn).logits   # [B, T, vocab]

        for b, i in enumerate(idx):
            p_len, r_len = len(prompt_ids_list[i]), len(response_ids_list[i])
            # logits at position t predict the token at t+1
            pred = logits[b, p_len - 1 : p_len + r_len - 1].float()
            target = input_ids[b, p_len : p_len + r_len]
            token_logp = pred.gather(-1, target[:, None]).squeeze(-1) - torch.logsumexp(pred, dim=-1)
            all_logps[i, :r_len] = token_logp
            mask[i, :r_len] = 1
        del logits

    return all_logps, mask


def compute_advantages(rewards, group_size=8, eps=1e-6):
    """rewards: flat list (num_questions * group_size), grouped question by question.
    Returns a flat tensor of (reward - group mean) / group std."""
    r = torch.tensor(rewards, dtype=torch.float32, device="cuda").view(-1, group_size)
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, keepdim=True)
    return ((r - mean) / (std + eps)).view(-1)


def grpo_update(model, optimizer, prompt_ids_list, resp_ids_list, advantages, pad_id,
                clip_eps=0.2, beta=0.0, micro_batch=4, normalizer=None, max_grad_norm=1.0):
    """One GRPO update. `normalizer` = number of responses to average over
    (pass the full batch size when zero-advantage responses were dropped)."""
    model.train()                       # gradient checkpointing only works in train mode
    params = [p for p in model.parameters() if p.requires_grad]
    N = len(resp_ids_list)
    norm = normalizer if normalizer is not None else N

    with torch.no_grad():
        old_logps, _ = compute_logprobs(model, prompt_ids_list, resp_ids_list, pad_id, micro_batch)
        ref_logps = None
        if beta > 0:
            with model.disable_adapter():          # base model without LoRA = reference model
                ref_logps, _ = compute_logprobs(model, prompt_ids_list, resp_ids_list, pad_id, micro_batch)

    optimizer.zero_grad()
    total_loss = 0.0
    for s in range(0, N, micro_batch):
        sl = slice(s, min(s + micro_batch, N))
        new_logps, m = compute_logprobs(model, prompt_ids_list[sl], resp_ids_list[sl], pad_id, micro_batch)
        L = m.shape[1]
        old = old_logps[sl, :L]
        A = advantages[sl].unsqueeze(1)                            # same advantage for every token

        ratio = torch.exp(new_logps - old)
        per_token = -torch.min(ratio * A, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * A)
        if beta > 0:                                               # KL penalty (k3 estimator)
            d = ref_logps[sl, :L] - new_logps
            per_token = per_token + beta * (torch.exp(d) - d - 1)

        per_seq = (per_token * m).sum(dim=1) / m.sum(dim=1)        # average over each response's tokens
        loss = per_seq.sum() / norm
        loss.backward()                                            # gradients accumulate across micro-batches
        total_loss += loss.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_grad_norm)
    optimizer.step()
    return total_loss, grad_norm.item()


# One counter for the whole Python process, shared by every LoraSyncer.
# vLLM caches adapters by id, so an id must never be reused while the same vLLM engine is alive
# (e.g. creating a second LoraSyncer in the same session must not start again from 1).
_LORA_IDS = itertools.count(1)


class LoraSyncer:
    """Saves the current LoRA and hands vLLM a LoRARequest with a never-reused id each time."""

    def __init__(self, sync_dir="/content/lora_sync"):
        self.sync_dir = sync_dir
        self.version = None

    def sync(self, model):
        self.version = next(_LORA_IDS)         # unique within this process
        model.save_pretrained(self.sync_dir)
        return LoRARequest(f"policy_v{self.version}", self.version, self.sync_dir)


def train_step(model, optimizer, llm, tok, syncer, dataset, lora_req,
               n_questions=32, group_size=8, max_tokens=512, temperature=1.0,
               beta=0.0, micro_batch=4):
    """One full GRPO step: sample -> generate -> score -> advantages -> update -> sync.
    Returns (new_lora_req, stats dict)."""
    t0 = time.time()

    # 1) Pick questions and build prompts
    batch = [dataset[i] for i in random.sample(range(len(dataset)), n_questions)]
    prompts = [make_prompt(tok, ex["question"]) for ex in batch]
    golds = [gold_answer(ex) for ex in batch]

    # 2) Generate group_size responses per question with the CURRENT policy
    sp = SamplingParams(n=group_size, temperature=temperature, max_tokens=max_tokens)
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    t_gen = time.time() - t0

    # 3) Score
    prompt_ids_list, resp_ids_list, texts, rewards = [], [], [], []
    for out, gold in zip(outs, golds):
        for o in out.outputs:
            prompt_ids_list.append(out.prompt_token_ids)
            resp_ids_list.append(list(o.token_ids))
            texts.append(o.text)
            rewards.append(reward(o.text, gold))

    # 4) Advantages; keep only responses that carry a learning signal
    adv = compute_advantages(rewards, group_size)
    keep = (adv != 0).nonzero().squeeze(1).tolist()

    # 5) Update LoRA (skip if every group was all-correct or all-wrong)
    t1 = time.time()
    loss, gnorm = 0.0, 0.0
    if keep:
        loss, gnorm = grpo_update(
            model, optimizer,
            [prompt_ids_list[i] for i in keep], [resp_ids_list[i] for i in keep], adv[keep],
            pad_id=tok.pad_token_id, beta=beta, micro_batch=micro_batch, normalizer=len(rewards),
        )
    t_train = time.time() - t1

    # 6) Sync the new LoRA to vLLM for the next step
    new_lora_req = syncer.sync(model)

    r = torch.tensor(rewards).view(-1, group_size)
    stats = {
        "reward_mean": r.mean().item(),
        "boxed_rate": sum(has_boxed(t) for t in texts) / len(texts),
        "resp_len_mean": sum(len(x) for x in resp_ids_list) / len(resp_ids_list),
        "frac_truncated": sum(o.finish_reason == "length" for out in outs for o in out.outputs) / len(texts),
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
