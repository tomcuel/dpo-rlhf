"""One config -> one run -> bandit/results/<sweep>/<run_name>/{config.yaml, meta.json, log.csv}.

Usage:
    python -m bandit.run --config bandit/configs/base.yaml
    python -m bandit.run --config bandit/configs/base.yaml --set method=rm_reinforce train.lr=0.5

Resumable: a checkpoint (policy table, optimizer state, RNG state, step) is written every
`train.checkpoint_every` steps; re-running the same command continues from it. A finished run
has a DONE file and is skipped.
"""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from bandit import algos
from bandit.data import covered_mask, sample_preferences
from bandit.env import make_bandit, softmax
from bandit.run_io import REPO_ROOT, load_config, seed_everything, write_run_metadata

METHODS = ("dpo", "unlikelihood", "preferred_ft", "rm_exact", "rm_reinforce", "exact_pg_true")


# ---------------------------------------------------------------------------------------------
def set_dotted(cfg: dict, dotted_key: str, value) -> None:
    """set_dotted(cfg, 'train.lr', 0.1) -> cfg['train']['lr'] = 0.1"""
    *path, last = dotted_key.split(".")
    node = cfg
    for k in path:
        node = node.setdefault(k, {})
    node[last] = value


def parse_overrides(pairs):
    out = {}
    for pair in pairs or []:
        key, raw = pair.split("=", 1)
        out[key] = yaml.safe_load(raw)        # "0.1" -> 0.1, "null" -> None, "bt" -> "bt"
    return out


def build_problem(cfg):
    """Environment + dataset. They use their OWN seeds, so that runs with different training seeds
    (or different methods) share exactly the same bandit and the same preference data."""
    e, d = cfg["env"], cfg["data"]
    env_rng = np.random.default_rng(e["env_seed"])
    bandit = make_bandit(e["n_prompts"], e["n_answers"], e["beta"], env_rng,
                         reward_scale=e["reward_scale"], ref_temperature=e["ref_temperature"])
    data_rng = np.random.default_rng(d["data_seed"])
    mask = covered_mask(bandit, d["coverage"], data_rng)
    data = sample_preferences(bandit, d["n_pairs"], d["label_mode"], data_rng,
                              flip_prob=d.get("flip_prob", 0.0), mask=mask)
    # Held-out pairs, drawn AFTER the training pairs from the same generator: adding them does not
    # change the training data. Used only for early stopping (a criterion available in practice,
    # unlike KL to pi*).
    val = None
    if d.get("n_val_pairs", 0) > 0:
        val = sample_preferences(bandit, d["n_val_pairs"], d["label_mode"], data_rng,
                                 flip_prob=d.get("flip_prob", 0.0), mask=mask)
    return bandit, data, val, mask


def minibatch(data, batch_size, rng):
    if not batch_size or batch_size >= len(data["x"]):
        return data
    idx = rng.choice(len(data["x"]), size=batch_size, replace=False)
    return {k: v[idx] for k, v in data.items()}


def fit_reward_model(bandit, data, cfg, rng):
    """Stage 2 of RLHF (Eq. 2) on the same preference data DPO uses. Tabular r_phi, init 0."""
    t = cfg["train"]
    r_phi = np.zeros_like(bandit.r_star)
    opt = algos.make_optimizer(t.get("rm_optimizer", "gd"), t["rm_lr"])
    for _ in range(t["rm_steps"]):
        _, grad = algos.reward_model_loss_and_grad(r_phi, minibatch(data, t.get("batch_size"), rng))
        r_phi = opt.update(r_phi, grad)
    loss, _ = algos.reward_model_loss_and_grad(r_phi, data)
    return r_phi, float(loss)


# ---------------------------------------------------------------------------------------------
def evaluate(bandit, theta, data, val, mask, train_loss, step):
    pi = softmax(theta)
    row = {
        "step": step,
        "train_loss": train_loss,
        "kl_to_star": bandit.kl_to_star(pi),                       # KL(pi || pi*), exact
        "objective": bandit.objective(pi),                         # Eq. 3 with r*, exact
        "opt_gap": bandit.optimal_objective() - bandit.objective(pi),
        "expected_reward": bandit.expected_reward(pi),
        "kl_to_ref": bandit.kl_to_ref(pi),
        "mass_uncovered": float(np.mean(np.sum(pi * ~mask, axis=-1))),
    }
    row.update(algos.dataset_stats(theta, bandit.log_pi_ref, data, bandit.beta))
    if val is not None:
        # DPO loss of the policy's implicit reward on held-out pairs (same formula for every method)
        row["val_loss"] = float(algos.dpo_loss_and_grad(theta, bandit.log_pi_ref, val, bandit.beta)[0])
    return row


def run(cfg: dict, out_root: Path) -> Path:
    method = cfg["method"]
    assert method in METHODS, f"method must be one of {METHODS}"
    run_dir = out_root / cfg.get("sweep", "adhoc") / cfg["name"]
    if (run_dir / "DONE").exists():
        print(f"[skip] {run_dir} already finished")
        return run_dir
    write_run_metadata(run_dir, cfg)

    rng = seed_everything(cfg["seed"])                 # training randomness only
    bandit, data, val, mask = build_problem(cfg)
    t = cfg["train"]
    ref = bandit.log_pi_ref

    # --- learned reward for the two-stage pipeline (cheap, recomputed deterministically on resume)
    r_phi = None
    if method.startswith("rm_"):
        r_phi, rm_loss = fit_reward_model(bandit, data, cfg, np.random.default_rng(cfg["seed"] + 10_000))
        with open(run_dir / "reward_model.json", "w") as f:
            json.dump({"final_rm_loss": rm_loss,
                       "pairwise_acc_vs_true": _rm_accuracy(bandit, r_phi, mask)}, f, indent=2)

    # --- initial policy: pi_theta = pi_ref (paper: pi_theta initialised at pi_SFT, Sec. 3)
    theta = bandit.ref_logits.copy()
    opt = algos.make_optimizer(t["optimizer"], t["lr"])
    start_step, rows = 0, []
    ckpt = run_dir / "checkpoint.npz"
    log_path = run_dir / "log.csv"
    if ckpt.exists():
        z = np.load(ckpt, allow_pickle=True)
        theta, start_step = z["theta"], int(z["step"])
        opt.load_state(z["opt_state"].item())
        rng.bit_generator.state = json.loads(str(z["rng_state"]))
        with open(log_path) as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= start_step]
        print(f"[resume] {run_dir.name} from step {start_step}")

    if method == "rm_exact":
        # "perfect RL solver" on the learned reward: closed form Eq. 4 with r_phi
        theta = bandit.optimal_logits(r_phi)
        rows = [evaluate(bandit, theta, data, val, mask, float("nan"), 0)]
        start_step = t["steps"]

    if start_step == 0 and not rows:
        rows.append(evaluate(bandit, theta, data, val, mask, float("nan"), 0))

    for step in range(start_step + 1, t["steps"] + 1):
        batch = minibatch(data, t.get("batch_size"), rng)
        if method == "dpo":
            loss, grad = algos.dpo_loss_and_grad(theta, ref, batch, bandit.beta)
        elif method == "unlikelihood":
            loss, grad = algos.unlikelihood_loss_and_grad(theta, ref, batch, t["alpha"])
        elif method == "preferred_ft":
            loss, grad = algos.preferred_ft_loss_and_grad(theta, ref, batch)
        elif method == "rm_reinforce":
            loss, grad = float("nan"), algos.reinforce_grad(theta, ref, r_phi, bandit.beta, rng, t["n_samples"])
        elif method == "exact_pg_true":
            loss, grad = float("nan"), algos.exact_objective_grad(theta, ref, bandit.r_star, bandit.beta)
        theta = opt.update(theta, grad)

        if step % t["log_every"] == 0 or step == t["steps"]:
            rows.append(evaluate(bandit, theta, data, val, mask, float(loss), step))
        if step % t["checkpoint_every"] == 0 or step == t["steps"]:
            _write_log(log_path, rows)
            np.savez(ckpt, theta=theta, step=step, opt_state=np.array(opt.state(), dtype=object),
                     rng_state=json.dumps(rng.bit_generator.state))

    _write_log(log_path, rows)
    ckpt.unlink(missing_ok=True)
    (run_dir / "DONE").touch()
    last = rows[-1]
    print(f"[done] {run_dir.name}: KL(pi||pi*)={float(last['kl_to_star']):.4f} "
          f"gap={float(last['opt_gap']):.4f} KL_ref={float(last['kl_to_ref']):.3f}")
    return run_dir


def _rm_accuracy(bandit, r_phi, mask):
    """Fraction of covered answer pairs (same prompt) ordered like r* by the learned reward."""
    good = total = 0
    for x in range(bandit.n_prompts):
        ys = np.flatnonzero(mask[x])
        for i in ys:
            for j in ys:
                if i < j and bandit.r_star[x, i] != bandit.r_star[x, j]:
                    total += 1
                    good += (r_phi[x, i] > r_phi[x, j]) == (bandit.r_star[x, i] > bandit.r_star[x, j])
    return good / max(total, 1)


def _write_log(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.lr=0.5")
    p.add_argument("--out", default=str(REPO_ROOT / "bandit" / "results"))
    args = p.parse_args()
    cfg = load_config(args.config)
    cfg = copy.deepcopy(cfg)
    for k, v in parse_overrides(args.set).items():
        set_dotted(cfg, k, v)
    run(cfg, Path(args.out))


if __name__ == "__main__":
    main()
