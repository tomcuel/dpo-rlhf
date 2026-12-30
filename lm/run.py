"""Runs one task from start to end: SFT -> pairs -> DPO, Unlikelihood and PPO-GT runs -> plot, table, texts.

    python -m lm.run --config lm/configs/imdb.yaml            (add --smoke for a tiny test run)

Results go to lm/results/<task>/. A step whose output exists is skipped: after an interruption, run the same
command again. The step that was interrupted restarts from its beginning.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from lm.dpo import dpo_loss, train_on_pairs, unlikelihood_loss
from lm.evaluate import evaluate_policy, plot, win_rate, write_table, write_texts
from lm.pairs import make_pairs
from lm.ppo import train_ppo
from lm.sft import train_sft
from lm.tasks import TASKS
from lm.utils import load_config, load_model, save_json, save_metadata, seed_everything


def run_task(cfg, root, task=None):
    from transformers import AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = task or TASKS[cfg["task"]](cfg, device)
    root.mkdir(parents=True, exist_ok=True)
    save_metadata(root, cfg)
    tok = AutoTokenizer.from_pretrained(cfg["model"])

    # 1. pi_ref
    if not (root / "sft.json").exists():
        t0 = time.time()
        seed_everything(cfg["seed"])
        train_sft(cfg, task, tok, device, root / "sft")
        save_json(root / "sft.json", {"seconds": time.time() - t0})
    ref = load_model(root / "sft", device)

    # 2. preference pairs, and held-out prompts for the evaluation
    if not (root / "pairs.json").exists():
        t0 = time.time()
        data = make_pairs(cfg, task, tok, ref, device)
        data["test_prompts"] = task.prompts(tok, "test", cfg["eval"]["n_prompts"], cfg["seed"] + 2)
        if "judge" in cfg:       # the real stories behind the test prompts, cut to the length of our answers
            stories = task.load_texts("test", cfg["eval"]["n_prompts"], cfg["seed"] + 2)
            data["references"] = [tok.decode(tok(s).input_ids[:cfg["max_new_tokens"]]) for s in stories]
        save_json(root / "pairs.json", {**data, "seconds": time.time() - t0})
    data = json.loads((root / "pairs.json").read_text())

    # 3. one folder per run; every run starts from pi_ref
    def run(name, train):
        if (root / name / "run.json").exists():
            print(f"[skip] {name}")
            return
        (root / name).mkdir(exist_ok=True)
        seed_everything(cfg["seed"])
        t0, model, points, samples = time.time(), load_model(root / "sft", device), [], {}

        def evaluate(step):
            point, samples["after"] = evaluate_policy(cfg, model, ref, tok, task, data["test_prompts"], device)
            samples.setdefault("before", samples["after"])         # step 0: the texts of pi_ref
            point.update(win_rate(samples["before"], samples["after"], len(data["test_prompts"])))
            points.append({"step": step, **point})
            print(f"[eval {name}] step {step}  reward {point['reward']:.3f}  kl {point['kl']:.3f}  "
                  f"win rate {point['win_rate']:.2f}")

        evaluate(0)                                                # pi = pi_ref: the KL must be 0
        log = train(model, evaluate)
        save_json(root / name / "samples.json", samples)           # texts before training and at the end
        save_json(root / name / "run.json", {"seconds": time.time() - t0, "points": points, "log": log})

    for beta in cfg["dpo"]["betas"]:
        run(f"dpo_beta{beta}", lambda m, ev: train_on_pairs(
            cfg, f"dpo beta={beta}", lambda *lp: dpo_loss(*lp, beta), m, tok, data["pairs"], device, ev))
    for alpha in cfg["dpo"]["alphas"]:
        run(f"unlikelihood_alpha{alpha}", lambda m, ev: train_on_pairs(
            cfg, f"unlikelihood alpha={alpha}", lambda pi_w, pi_l, *ref: unlikelihood_loss(pi_w, pi_l, alpha),
            m, tok, data["pairs"], device, ev))
    for kl in cfg["ppo"]["target_kls"]:
        run(f"ppo_kl{kl}", lambda m, ev: train_ppo(cfg, kl, m, ref, tok, task, data["prompts"], device, ev))

    # 4. what we show
    write_table(root)
    write_texts(root, cfg["eval"]["n_answers"])
    plot(root, f"{root.name}: reward vs distance to the reference")
    print(f"[done] {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.smoke)
    run_task(cfg, Path(__file__).parent / "results" / (cfg["task"] + ("_smoke" if args.smoke else "")))
