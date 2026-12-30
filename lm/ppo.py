"""Step 3b - PPO-GT: PPO on the TRUE reward, the paper's oracle RL baseline (Sec. 6). No reward model.

One iteration:
  1. sample one answer per prompt from pi, score it (scores normalised with running mean / std)
  2. reward per token: -kl_coef (log pi - log pi_ref), plus the score on the last token        (Eq. 3)
  3. advantages with GAE, from a value head on GPT-2's last hidden state
  4. a few epochs of minibatch updates: clipped policy loss + clipped value loss
  5. adapt kl_coef so that the KL tracks target_kl (the paper indexes its PPO runs by target KL, Sec. 6.1)
Spreading the KL over tokens and the adaptive controller are the usual RLHF conventions (Ziegler et al., Stiennon
et al.), recalled and not stated in the DPO paper: ⚠️ unverified.

Tensors are (B, T); `mask` = 1 where the policy chose an answer token.
"""
import numpy as np
import torch

from lm.utils import build_batch, generate, token_logprobs


# ---------------------------------------------------------------- the maths
def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def whiten(x, mask, eps=1e-8):
    """Standardise over the masked entries (advantage normalisation, a variance-reduction trick)."""
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) / torch.sqrt(var + eps) * mask


def token_rewards(score, logp, ref_logp, mask, kl_coef):
    """Per-token reward: -kl_coef * (log pi - log ref) on every answer token, + score on the last one."""
    rewards = -kl_coef * (logp - ref_logp) * mask
    last = (mask.cumsum(1) == mask.sum(1, keepdim=True)) & mask.bool()   # last answer position of each row
    return rewards + last.float() * score.unsqueeze(1)


def gae(rewards, values, mask, gamma=1.0, lam=0.95):
    """Generalised advantage estimation (Schulman et al. 2016; course lesson 4: TD error as advantage).
        delta_t = r_t + gamma V_{t+1} - V_t          (V after the last answer token = 0: episode ends)
        A_t     = delta_t + gamma lam A_{t+1}
    lam = 0: one-step TD error (A2C); lam = 1: Monte Carlo return minus V (REINFORCE with baseline).
    Returns (advantages, returns = A + V), both zero outside the mask."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    running = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(T)):
        next_mask = mask[:, t + 1] if t + 1 < T else torch.zeros_like(mask[:, t])
        next_value = values[:, t + 1] * next_mask if t + 1 < T else torch.zeros_like(values[:, t])
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        running = (delta + gamma * lam * running * next_mask) * mask[:, t]
        adv[:, t] = running
    return adv, (adv + values) * mask


def policy_loss(logp_new, logp_old, adv, mask, clip=0.2):
    """PPO clipped surrogate (Schulman et al. 2017), to MINIMISE:
        ratio = pi_new / pi_old (lesson 4, importance sampling: the rollouts came from pi_old)
        loss  = mean( max(-A ratio, -A clip(ratio, 1-eps, 1+eps)) )
    Returns (loss, fraction of clipped tokens, approximate KL(pi_old || pi_new))."""
    log_ratio = logp_new - logp_old
    ratio = torch.exp(log_ratio)
    loss = masked_mean(torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - clip, 1 + clip)), mask)
    clipfrac = masked_mean(((ratio - 1).abs() > clip).float(), mask)
    approx_kl = masked_mean((ratio - 1) - log_ratio, mask)          # >= 0, unbiased estimator ⚠️ (Schulman's "k3")
    return loss, clipfrac.detach(), approx_kl.detach()


def value_loss(v_new, v_old, returns, mask, clip=0.2):
    """Clipped value loss: the critic may not move more than `clip` from its rollout-time value."""
    v_clipped = v_old + torch.clamp(v_new - v_old, -clip, clip)
    return 0.5 * masked_mean(torch.max((v_new - returns) ** 2, (v_clipped - returns) ** 2), mask)


class AdaptiveKLController:
    """Adjusts kl_coef so that the measured KL tracks `target` (Ziegler et al. 2019 ⚠️ recalled):
        e = clip(KL / target - 1, -0.2, 0.2),   kl_coef <- kl_coef * (1 + e * n_steps / horizon).
    The paper's PPO runs are indexed by "target KL in {3, 6, 9, 12}" (Sec. 6.1) ⚠️ we assume this controller."""
    def __init__(self, init_coef: float, target: float, horizon: float):
        self.value, self.target, self.horizon = init_coef, target, horizon

    def update(self, current_kl: float, n_steps: int) -> None:
        err = min(max(current_kl / self.target - 1.0, -0.2), 0.2)
        self.value *= 1.0 + err * n_steps / self.horizon


class RunningMoments:
    """Running mean / std of the scores, for reward normalisation. Sec. 6: the paper's own PPO-GT is "a
    modified version that normalizes rewards and further tunes hyperparameters"; HOW it normalises is not
    given ⚠️ (we standardise with running statistics). Chan et al. parallel update of mean and variance."""
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 0

    def update(self, x: torch.Tensor) -> None:
        n = x.numel()
        m, v = x.mean().item(), x.var(unbiased=False).item()
        delta, total = m - self.mean, self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + v * n + delta ** 2 * self.count * n / total) / total
        self.count = total


# ---------------------------------------------------------------- the training loop
class PolicyWithValue(torch.nn.Module):
    """GPT-2 + a linear value head: V(s_t) is read where the logits choose token t+1."""
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.value_head = torch.nn.Linear(lm.config.hidden_size, 1)
        torch.nn.init.zeros_(self.value_head.weight)
        torch.nn.init.zeros_(self.value_head.bias)

    def forward(self, ids, attn):
        out = self.lm(input_ids=ids, attention_mask=attn, output_hidden_states=True)
        return token_logprobs(out.logits, ids), self.value_head(out.hidden_states[-1]).squeeze(-1)[:, :-1]


def train_ppo(cfg, target_kl, lm, ref, tok, task, prompts, device, evaluate):
    """Trains `lm` in place. `evaluate(step)` is called every `eval_every` iterations. Returns the log."""
    p, log = cfg["ppo"], []
    model = PolicyWithValue(lm).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    controller = AdaptiveKLController(p["init_kl_coef"], target_kl, p["kl_horizon"])
    moments = RunningMoments()
    rng = np.random.default_rng(cfg["seed"])

    for it in range(p["iterations"]):
        # 1. rollout and true reward
        x = [prompts[i] for i in rng.choice(len(prompts), p["rollout_prompts"])]
        y = [a[0] for a in generate(lm, tok, x, 1, cfg["max_new_tokens"], seed=cfg["seed"] * 7919 + it)]
        raw = torch.tensor(task.reward([tok.decode(a) for a in x], [tok.decode(a, skip_special_tokens=True) for a in y]),
                           device=device)
        moments.update(raw)
        score = (raw - moments.mean) / (moments.var ** 0.5 + 1e-8)

        # 2-3. token rewards and advantages, computed once with the rollout policy
        ids, attn, ans = build_batch(x, y, tok.eos_token_id, device)
        mask = ans[:, 1:].float()
        with torch.no_grad():
            old_logp, values = model(ids, attn)
            ref_logp = token_logprobs(ref(input_ids=ids, attention_mask=attn).logits, ids)
        values = values * mask
        adv, returns = gae(token_rewards(score, old_logp, ref_logp, mask, controller.value), values, mask,
                           p["gamma"], p["lam"])
        adv = whiten(adv, mask)
        kl = ((old_logp - ref_logp) * mask).sum(1).mean().item()

        # 4. updates
        stats = []
        for _ in range(p["epochs"]):
            for mb in torch.randperm(len(x), device=device).split(p["minibatch_size"]):
                logp, v = model(ids[mb], attn[mb])
                pg, clipfrac, approx_kl = policy_loss(logp, old_logp[mb], adv[mb], mask[mb], p["clip"])
                vf = value_loss(v, values[mb], returns[mb], mask[mb], p["clip"])
                opt.zero_grad()
                (pg + p["vf_coef"] * vf).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), p["max_grad_norm"])
                opt.step()
                stats.append([pg.item(), vf.item(), clipfrac.item(), approx_kl.item()])

        # 5. KL controller
        controller.update(kl, n_steps=len(x))
        log.append({"step": it + 1, "reward": raw.mean().item(), "kl": kl, "kl_coef": controller.value,
                    **dict(zip(["policy_loss", "value_loss", "clipfrac", "approx_kl"], np.mean(stats, 0).tolist()))})
        if it % p["log_every"] == 0:
            print(f"[ppo target_kl={target_kl}] iteration {it + 1}/{p['iterations']}  reward {log[-1]['reward']:.3f}  kl {kl:.2f}")
        if (it + 1) % p["eval_every"] == 0 or it == p["iterations"] - 1:
            evaluate(it + 1)
    return log
