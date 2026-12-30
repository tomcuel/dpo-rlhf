"""Shared helpers: config, files, sampling, and log-probabilities of an answer.

Convention: only ANSWER tokens count (prompt and padding are masked), including the final EOS if generated.
Everything runs in float32 and without dropout, so pi_theta and pi_ref agree exactly at step 0.
"""
import json
import os
import random
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
import yaml


# ---------------------------------------------------------------- config and files
def load_config(path, smoke=False):
    """`smoke=True` replaces some values by the tiny ones of the config's `smoke` section."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    small = cfg.pop("smoke")
    if smoke:
        for key, value in small.items():
            cfg[key] = {**cfg[key], **value} if isinstance(value, dict) else value
    return cfg


def save_json(path, obj):
    """Write then rename: a file that exists is always complete. run.py relies on it to skip finished steps."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def save_metadata(root, cfg):
    """Config, git commit and hardware next to the results."""
    import transformers
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    save_json(root / "meta.json", {
        "config": cfg, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain")),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(path, device):
    """from_pretrained returns the model in eval mode: we keep it there, i.e. no dropout even in training."""
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)


# ---------------------------------------------------------------- sampling
@torch.no_grad()
def generate(model, tok, prompts, n, max_new_tokens, seed, batch_size=32):
    """n answers per prompt, sampled from the model itself (temperature 1). Returns [prompt][k] = token ids."""
    torch.manual_seed(seed)
    device, eos, out = next(model.parameters()).device, tok.eos_token_id, []
    for i in range(0, len(prompts), batch_size):
        group = prompts[i:i + batch_size]
        T = max(map(len, group))                                   # left padding: every prompt ends at T
        ids = torch.tensor([[eos] * (T - len(p)) + p for p in group], device=device)
        attn = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in group], device=device)
        gen = model.generate(input_ids=ids, attention_mask=attn, do_sample=True, temperature=1.0, top_k=0,
                             max_new_tokens=max_new_tokens, num_return_sequences=n, pad_token_id=eos)
        new = [g[: g.index(eos) + 1] if eos in g else g for g in gen[:, T:].tolist()]    # cut after the EOS
        out += [new[j * n:(j + 1) * n] for j in range(len(group))]
    return out


# ---------------------------------------------------------------- log-probabilities
def build_batch(prompts, answers, pad_id, device):
    """prompt + answer, right-padded -> input_ids, attention_mask, answer_mask, each (B, T)."""
    T = max(len(p) + len(a) for p, a in zip(prompts, answers))
    ids = torch.full((len(prompts), T), pad_id)
    attn, ans = torch.zeros_like(ids), torch.zeros_like(ids)
    for i, (p, a) in enumerate(zip(prompts, answers)):
        n = len(p) + len(a)
        ids[i, :n] = torch.tensor(p + a)
        attn[i, :n] = 1
        ans[i, len(p):n] = 1
    return ids.to(device), attn.to(device), ans.to(device)


def token_logprobs(logits, ids):
    """log pi(token t | tokens before t) for t = 1..T-1: the logits at position t-1 predict token t."""
    return F.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def answer_logprob(model, ids, attn, ans):
    """log pi(y|x) = sum over the answer tokens, shape (B,)."""
    logits = model(input_ids=ids, attention_mask=attn).logits
    return (token_logprobs(logits, ids) * ans[:, 1:]).sum(1)


@torch.no_grad()
def sequence_kl(policy, ref, ids, attn, ans):
    """KL(pi || pi_ref) for answers SAMPLED FROM pi: sum over the answer positions of the KL between the two
    next-token distributions ("the sum of the per-timestep KL-divergences", Sec. 6.1, footnote 3)."""
    lp = F.log_softmax(policy(input_ids=ids, attention_mask=attn).logits[:, :-1], -1)
    lq = F.log_softmax(ref(input_ids=ids, attention_mask=attn).logits[:, :-1], -1)
    return ((lp.exp() * (lp - lq)).sum(-1) * ans[:, 1:]).sum(1)
