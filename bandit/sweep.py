"""Run a grid of bandit runs from one base config. Each grid point is saved with its fully
resolved config.yaml, so "one config = one run" still holds (CLAUDE.md §7).

Usage:
    python -m bandit.sweep --config bandit/configs/c5_labels_vs_beta.yaml
The config's `grid:` section maps dotted keys to lists of values, e.g.
    grid:
      method: [dpo, rm_reinforce]
      env.beta: [0.1, 1.0]
      seed: [0, 1, 2]
Already finished runs are skipped, so an interrupted sweep is resumed by re-running it.
"""
import argparse
import copy
import itertools
from pathlib import Path

from bandit.run import parse_overrides, run, set_dotted
from bandit.run_io import REPO_ROOT, load_config


def expand(cfg: dict):
    grid = cfg.pop("grid", {}) or {}
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        child = copy.deepcopy(cfg)
        parts = []
        for k, v in zip(keys, values):
            set_dotted(child, k, v)
            parts.append(f"{k.split('.')[-1]}={v}")
        child["name"] = "__".join(parts) if parts else cfg.get("name", "run")
        yield child


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out", default=str(REPO_ROOT / "bandit" / "results"))
    args = p.parse_args()
    cfg = load_config(args.config)
    for k, v in parse_overrides(args.set).items():
        set_dotted(cfg, k, v)
    for child in expand(cfg):
        run(child, Path(args.out))


if __name__ == "__main__":
    main()
