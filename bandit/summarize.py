"""Turn the sweep logs into the tables of bandit/results/summary.md (no number is typed by hand).

Usage:  python -m bandit.summarize            (reads bandit/results/<sweep>/, writes bandit/results/summary.md)

Every cell is "mean ± std (n)" over runs = bandit instances (env_seed) × datasets (data_seed).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from bandit.plots import load_sweep
from bandit.run_io import REPO_ROOT, git_info

ROOT = REPO_ROOT / "bandit" / "results"


def fmt(series):
    s = series.dropna()
    if len(s) == 0:
        return "–"
    return f"{s.mean():.4g} ± {s.std(ddof=1) if len(s) > 1 else 0:.2g} ({len(s)})"


def table(df, rows, cols, value):
    """Markdown table: one row per value of `rows`, one column per value of `cols`."""
    piv = df.groupby([rows, cols])[value].apply(fmt).unstack(cols)
    header = f"| {rows.split('.')[-1]} \\ {cols.split('.')[-1]} | " + " | ".join(map(str, piv.columns)) + " |"
    sep = "|" + "---|" * (len(piv.columns) + 1)
    lines = [header, sep]
    for idx, r in piv.iterrows():
        lines.append(f"| {idx} | " + " | ".join(str(r[c]) for c in piv.columns) + " |")
    return "\n".join(lines)


def optimal_kl_to_ref(row) -> float:
    """KL(pi* || pi_ref) of the TRUE optimum (Eq. 4 with r*), rebuilt from the run's env config:
    the reference value a method should reach if it solved Eq. 3 exactly."""
    from bandit.env import make_bandit
    b = make_bandit(int(row["env.n_prompts"]), int(row["env.n_answers"]), float(row["env.beta"]),
                    np.random.default_rng(int(row["env.env_seed"])),
                    reward_scale=float(row["env.reward_scale"]),
                    ref_temperature=float(row["env.ref_temperature"]))
    return b.kl_to_ref(b.pi_star())


def last_rows(df):
    return df.loc[df.groupby("run")["step"].idxmax()]


def first_rows(df):
    return df.loc[df.groupby("run")["step"].idxmin()]


def section_methods(out):
    df = load_sweep(ROOT / "c1_c3_methods")
    last = last_rows(df)
    out.append("## C1–C3 — methods vs number of pairs (`c1_c3_methods`)\n")
    out.append("Final KL(π‖π*) (exact):\n")
    out.append(table(last, "method", "data.n_pairs", "kl_to_star"))
    out.append("\nFinal KL(π‖π_ref):\n")
    out.append(table(last, "method", "data.n_pairs", "kl_to_ref"))
    # DPO vs RM pipelines on matched (bandit, dataset, n_pairs)
    key = ["env.env_seed", "data.data_seed", "data.n_pairs"]
    piv = last.pivot_table(index=key, columns="method", values="kl_to_star")
    for other in ("rm_exact", "rm_reinforce"):
        diff = (piv["dpo"] - piv[other]).abs()
        out.append(f"\nmax |KL*(dpo) − KL*({other})| over {len(diff)} matched settings: {diff.max():.2e}")
    out.append("")

    # early stopping for DPO
    d = df[df.method == "dpo"]
    rows = []
    for run, g in d.groupby("run"):
        g = g[g.step > 0]
        rows.append({
            "n_pairs": g["data.n_pairs"].iloc[0],
            "final": g["kl_to_star"].iloc[-1],
            "best_possible (min over training)": g["kl_to_star"].min(),
            "stopped at min val_loss": g.loc[g["val_loss"].idxmin(), "kl_to_star"],
            "stop step": g.loc[g["val_loss"].idxmin(), "step"],
        })
    es = pd.DataFrame(rows)
    out.append("## Early stopping for DPO (`c1_c3_methods`, 500 held-out pairs)\n")
    out.append("KL(π‖π*) at the end, at its minimum along training (oracle, not available in practice), "
               "and at the step with the lowest held-out DPO loss:\n")
    cols = ["final", "best_possible (min over training)", "stopped at min val_loss", "stop step"]
    out.append("| n_pairs | " + " | ".join(cols) + " |")
    out.append("|" + "---|" * (len(cols) + 1))
    for n, g in es.groupby("n_pairs"):
        out.append(f"| {n} | " + " | ".join(fmt(g[c]) for c in cols) + " |")
    better = (es["stopped at min val_loss"] < es["final"]).mean()
    out.append(f"\nFraction of DPO runs where validation stopping beats training to the end: {better:.2f} "
               f"({len(es)} runs)\n")


def section_weighting(out):
    df = load_sweep(ROOT / "c4_weighting")
    last, first = last_rows(df).set_index("run"), first_rows(df).set_index("run")
    last["d_logp_w"] = last["logp_w"] - first["logp_w"]
    last["d_logp_l"] = last["logp_l"] - first["logp_l"]
    out.append("## C4 / C6 — weighting and log-probabilities (`c4_weighting`)\n")
    out.append("| method | final KL(π‖π*) | final KL(π‖π_ref) | Δ mean log π(y_w) | Δ mean log π(y_l) | runs with Δ log π(y_w) < 0 |")
    out.append("|---|---|---|---|---|---|")
    for m, g in last.groupby("method"):
        out.append(f"| {m} | {fmt(g.kl_to_star)} | {fmt(g.kl_to_ref)} | {fmt(g.d_logp_w)} | "
                   f"{fmt(g.d_logp_l)} | {(g.d_logp_w < 0).sum()}/{len(g)} |")
    out.append("\nΔ = value at the last step − value at step 0 (π = π_ref), averaged over the training pairs.\n")


def section_labels(out):
    df = load_sweep(ROOT / "c5_labels_vs_beta")
    df = df[df.method == "dpo"]
    last = last_rows(df)
    out.append("## C5 — label type vs β (`c5_labels_vs_beta`, DPO, Adam, 5000 steps)\n")
    out.append("Final KL(π‖π_ref):\n")
    out.append(table(last, "data.label_mode", "env.beta", "kl_to_ref"))
    opt = last[last["data.label_mode"] == "bt"].copy()
    opt["kl_to_ref"] = opt.apply(optimal_kl_to_ref, axis=1)
    opt["data.label_mode"] = "π* (exact, for reference)"
    out.append("\nSame table for the exact optimum π* of Eq. 3 (what β is supposed to produce):\n")
    out.append(table(opt, "data.label_mode", "env.beta", "kl_to_ref"))
    mid = df[df.step == df.step.max() // 2].set_index("run")["kl_to_ref"]
    end = last.set_index("run")["kl_to_ref"]
    growth = (end - mid).rename("growth").to_frame().join(last.set_index("run")[["data.label_mode", "env.beta"]])
    out.append(f"\nKL(π‖π_ref) growth between step {df.step.max() // 2} and the last step (still moving = no finite optimum):\n")
    out.append(table(growth, "data.label_mode", "env.beta", "growth"))
    out.append("\nFinal mean log π(y_l) on the training pairs:\n")
    out.append(table(last, "data.label_mode", "env.beta", "logp_l"))
    out.append("")


def section_scale(out):
    df = load_sweep(ROOT / "reward_scale")
    last = last_rows(df)
    out.append("## Reward scale (`reward_scale`, DPO, Adam, 5000 steps)\n")
    for beta in sorted(last["env.beta"].unique()):
        out.append(f"Final KL(π‖π_ref), β = {beta}:\n")
        sub = last[last["env.beta"] == beta].copy()
        opt = sub[sub["data.label_mode"] == "bt"].copy()
        opt["kl_to_ref"] = opt.apply(optimal_kl_to_ref, axis=1)
        opt["data.label_mode"] = "π* (exact)"
        out.append(table(pd.concat([sub, opt]), "data.label_mode", "env.reward_scale", "kl_to_ref"))
        out.append("")
    out.append("Final KL(π‖π*) with BT labels (labels really come from r* here):\n")
    out.append(table(last[last["data.label_mode"] == "bt"], "env.beta", "env.reward_scale", "kl_to_star"))
    out.append("")


def section_coverage(out):
    df = load_sweep(ROOT / "coverage")
    last = last_rows(df)
    key = ["env.env_seed", "data.data_seed", "data.coverage"]
    ref_mass = (df[(df.method == "dpo") & (df.step == 0)].set_index(key)["mass_uncovered"]
                .rename("mass_uncovered_ref"))   # step 0 = pi_ref, same data for both methods
    last = last.join(ref_mass, on=key)
    out.append("## Coverage (`coverage`)\n")
    out.append("Probability mass on answers never seen in the data: under π_ref (step 0) and after training:\n")
    out.append("| coverage | method | mass under π_ref | mass after training | final KL(π‖π*) |")
    out.append("|---|---|---|---|---|")
    for (c, m), g in last.groupby(["data.coverage", "method"]):
        out.append(f"| {c} | {m} | {fmt(g.mass_uncovered_ref)} | {fmt(g.mass_uncovered)} | {fmt(g.kl_to_star)} |")
    piv = last.pivot_table(index=key,
                                         columns="method", values="kl_to_star")
    out.append(f"\nmax |KL*(dpo) − KL*(rm_exact)|: {(piv['dpo'] - piv['rm_exact']).abs().max():.2e}\n")


def main():
    g = git_info()
    out = ["# Bandit results — generated by `python -m bandit.summarize`\n",
           f"Code state when summarised: commit `{g['commit']}`, uncommitted changes: {g['dirty']}. "
           "Configs: `bandit/configs/`. Cells: mean ± std (number of runs).\n"]
    for section in (section_methods, section_weighting, section_labels, section_scale, section_coverage):
        try:
            section(out)
        except (SystemExit, FileNotFoundError) as e:
            out.append(f"_{section.__name__}: skipped ({e})_\n")
    path = ROOT / "summary.md"
    path.write_text("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
