"""Step 1 - SFT: fine-tune GPT-2 on the task's texts with the usual next-token loss. Gives pi_ref."""
import numpy as np
import torch

from lm.utils import build_batch, load_model, token_logprobs


def train_sft(cfg, task, tok, device, out):
    s = cfg["sft"]
    texts = task.sft_texts(s["n_texts"], cfg["seed"])
    data = [(tok(t).input_ids + [tok.eos_token_id])[:s["max_len"]] for t in texts]
    model = load_model(cfg["model"], device)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=0.0)

    order = np.random.default_rng(cfg["seed"]).permutation(len(data))       # 1 epoch, as in App. C.1
    n_steps = len(data) // s["batch_size"]
    for step in range(n_steps):
        batch = [data[i] for i in order[step * s["batch_size"]:(step + 1) * s["batch_size"]]]
        # first token = "prompt", the rest = "answer": the masked log-prob is the language-model loss
        ids, attn, ans = build_batch([b[:1] for b in batch], [b[1:] for b in batch], tok.eos_token_id, device)
        logits = model(input_ids=ids, attention_mask=attn).logits
        loss = -(token_logprobs(logits, ids) * ans[:, 1:]).sum() / ans.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % s["log_every"] == 0 or step == n_steps - 1:
            print(f"[sft] step {step + 1}/{n_steps}  loss {loss.item():.3f}")
    model.save_pretrained(out)
    tok.save_pretrained(out)
