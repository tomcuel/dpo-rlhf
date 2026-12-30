"""Step 3a - the two methods that learn from the pairs: DPO (Eq. 7) and the Unlikelihood baseline (App. C.3).
Only the loss changes. Settings of App. B: RMSprop, lr 1e-6, batch 64, 150 warm-up steps."""
import numpy as np
import torch
import torch.nn.functional as F

from lm.utils import answer_logprob, build_batch


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """All inputs are log pi(y|x), shape (B,). With the implicit reward r = beta log pi/pi_ref (Sec. 5),
    the loss is -log sigmoid(r_w - r_l)."""
    return -F.logsigmoid(beta * (pi_w - ref_w) - beta * (pi_l - ref_l))


def unlikelihood_loss(pi_w, pi_l, alpha):
    """Raise log pi(y_w), lower log pi(y_l). No reference model, and nothing stops log pi(y_l) from going to
    -infinity: this is what DPO's weight prevents (Sec. 4, Table 3)."""
    return -pi_w + alpha * pi_l


def train_on_pairs(cfg, name, loss_fn, model, tok, pairs, device, evaluate):
    """Trains `model` in place with loss_fn(pi_w, pi_l, ref_w, ref_l). `evaluate(step)` is called every `eval_every` steps. Returns the log."""
    d, eos = cfg["dpo"], tok.eos_token_id
    opt = torch.optim.RMSprop(model.parameters(), lr=d["lr"])
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / d["warmup_steps"]))
    steps_per_epoch = max(1, len(pairs) // d["batch_size"])
    n_steps, log = steps_per_epoch * d["epochs"], []

    for step in range(n_steps):
        epoch, i = divmod(step, steps_per_epoch)
        order = np.random.default_rng([cfg["seed"], epoch]).permutation(len(pairs))
        batch = [pairs[k] for k in order[i * d["batch_size"]:(i + 1) * d["batch_size"]]]
        opt.zero_grad()
        stats = []
        # the batch is split in small pieces to fit in memory; the gradients add up to the full-batch one
        for k in range(0, len(batch), d["micro_batch_size"]):
            part = batch[k:k + d["micro_batch_size"]]
            x = [p["x"] for p in part]
            y = [p["y_w"] for p in part] + [p["y_l"] for p in part]
            pi = answer_logprob(model, *build_batch(x + x, y, eos, device))
            pi_w, pi_l = pi.chunk(2)
            ref_w, ref_l = (torch.tensor([p[key] for p in part], device=device) for key in ("ref_w", "ref_l"))
            loss = loss_fn(pi_w, pi_l, ref_w, ref_l)
            (loss.sum() / len(batch)).backward()
            margin = ((pi_w - ref_w) - (pi_l - ref_l)).detach()          # > 0: the pair is well ordered
            stats.append(torch.stack([loss.detach(), (margin > 0).float(), margin, pi_w.detach(), pi_l.detach()]))
        torch.nn.utils.clip_grad_norm_(model.parameters(), d["max_grad_norm"])
        opt.step()
        warmup.step()

        means = torch.cat(stats, 1).mean(1).tolist()
        log.append({"step": step + 1, **dict(zip(["loss", "accuracy", "margin", "logp_w", "logp_l"], means))})
        if step % d["log_every"] == 0:
            print(f"[{name}] step {step + 1}/{n_steps}  loss {means[0]:.3f}  accuracy {means[1]:.2f}")
        if (step + 1) % d["eval_every"] == 0 or step == n_steps - 1:
            evaluate(step + 1)
    return log
