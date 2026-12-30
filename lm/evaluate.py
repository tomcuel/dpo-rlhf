"""Step 4 - what we show: reward-KL plot (our version of Fig. 2 left), win rate, and texts before / after."""
import json

import numpy as np

from lm.utils import build_batch, generate, sequence_kl


def evaluate_policy(cfg, policy, ref, tok, task, prompts, device, batch_size=16):
    """One point of the plot: mean true reward and mean KL(pi || pi_ref) of sampled answers, plus the texts."""
    answers = generate(policy, tok, prompts, cfg["eval"]["n_answers"], cfg["max_new_tokens"], cfg["seed"] + 3)
    x = [p for p, ys in zip(prompts, answers) for _ in ys]
    y = [a for ys in answers for a in ys]
    x_text, y_text = [tok.decode(p) for p in x], [tok.decode(a, skip_special_tokens=True) for a in y]
    rewards, kls = task.reward(x_text, y_text), []
    for i in range(0, len(y), batch_size):
        batch = build_batch(x[i:i + batch_size], y[i:i + batch_size], tok.eos_token_id, device)
        kls += sequence_kl(policy, ref, *batch).tolist()
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
    point = {"reward": float(np.mean(rewards)), "reward_se": se(rewards), "kl": float(np.mean(kls)), "kl_se": se(kls)}
    samples = [{"prompt": a, "answer": b, "reward": r, "kl": k} for a, b, r, k in zip(x_text, y_text, rewards, kls)]
    return point, samples


def win_rate(before, after, n_prompts):
    """How often a text of the trained model beats a text of pi_ref on the same prompt (ties count 1/2).
    The judge is the true reward, not GPT-4 as in Sec. 6.2. Every "after" text is compared with every "before"
    text of its prompt. Returns the mean over the prompts and its standard error."""
    b = np.array([s["reward"] for s in before]).reshape(n_prompts, 1, -1)
    a = np.array([s["reward"] for s in after]).reshape(n_prompts, -1, 1)
    per_prompt = ((a > b) + 0.5 * (a == b)).mean((1, 2))
    return {"win_rate": float(per_prompt.mean()), "win_rate_se": float(per_prompt.std(ddof=1) / np.sqrt(n_prompts))}


def load_runs(root):
    return {f.parent.name: json.loads(f.read_text())["points"] for f in sorted(root.glob("*/run.json"))}


def write_table(root):
    """table.md: the end of every run, next to pi_ref."""
    runs = load_runs(root)
    rows = ["| Run | Reward | KL | Win rate vs π_ref |", "|---|---|---|---|"]
    start = next(iter(runs.values()))[0]
    for name, p in [("π_ref (before)", start)] + [(name, points[-1]) for name, points in runs.items()]:
        rows.append(f"| {name} | {p['reward']:.3f} ± {p['reward_se']:.3f} | {p['kl']:.2f} ± {p['kl_se']:.2f} "
                    f"| {p['win_rate']:.2f} ± {p['win_rate_se']:.2f} |")
    (root / "table.md").write_text("\n".join(rows) + "\n")


def write_texts(root, n_answers, n_shown=5):
    """texts.md: the same prompts before training and after each run. Always the first prompts and the first
    answer of each, so that the examples are not hand-picked."""
    samples = {name: json.loads((root / name / "samples.json").read_text()) for name in load_runs(root)}
    line = lambda name, s: f"- **{name}** (reward {s['reward']:.2f}): {' '.join(s['answer'].split())}"
    out, first = [], next(iter(samples.values()))["before"]
    for i in range(0, min(n_shown * n_answers, len(first)), n_answers):
        out += [f"### {' '.join(first[i]['prompt'].split())}", line("before", first[i])]
        out += [line(name, s["after"][i]) for name, s in samples.items()] + [""]
    (root / "texts.md").write_text("\n".join(out))


def plot(root, title):
    """Every evaluation of every run, joined in training order; the last one is the big marker."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, points in load_runs(root).items():
        kl, reward = [p["kl"] for p in points], [p["reward"] for p in points]
        line, = ax.plot(kl, reward, {"dpo": "o-", "ppo": "s--", "unl": "^:"}[name[:3]], ms=3, lw=1, label=name)
        last = points[-1]
        ax.errorbar(last["kl"], last["reward"], last["reward_se"], last["kl_se"], "o", ms=8, color=line.get_color())
    ax.set(xlabel="KL(π ‖ π_ref)", ylabel="mean true reward", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "reward_vs_kl.png", dpi=150)
    plt.close(fig)
