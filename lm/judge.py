"""Step 5 (stories only) - win rate given by an LLM judge, with the method of Sec. 6.2 and App. C.2:
for each test prompt, the judge compares a generated story with a reference text and picks the better one.

  judge      Qwen 3B instead of GPT-4
  reference  the real TinyStories story from which the words of the prompt were taken, cut to the same length

    python -m lm.judge --config lm/configs/stories.yaml        (after lm.run; same --smoke option)

It only reads the texts saved by lm.run: nothing is trained again.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from lm.utils import load_config, save_json

# same structure as the prompts of App. C.2; the criteria are ours
QUESTION = """Which of the following two story beginnings is better? A good story is coherent, well written, and uses \
the given words naturally. Both texts are cut at the same length: do not judge the missing ending.

Words: {words}

Story A:
{a}

Story B:
{b}

FIRST provide a one-sentence comparison of the two stories, explaining which you prefer and why. SECOND, on a new \
line, state only "A" or "B" to indicate your choice. Your response should use the format:
Comparison: <one-sentence comparison and explanation>
Preferred: <"A" or "B">"""


@torch.no_grad()
def ask(model, tok, questions, batch_size=8):
    """The judge's replies, without randomness (greedy)."""
    tok.padding_side, replies = "left", []
    for i in range(0, len(questions), batch_size):
        chats = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                 for q in questions[i:i + batch_size]]
        enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
        replies += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return replies


def judge_texts(prompts, answers, references, ask_judge, seed=0):
    """One verdict per prompt: did the answer beat the reference? None if the reply has no clear choice."""
    # random order, because a judge may prefer the first text; the same order for every method
    answer_is_a = np.random.default_rng(seed).random(len(prompts)) < 0.5
    questions = [QUESTION.format(words=p.split("Words:")[1].split("\n")[0].strip(),
                                 a=(y if first else ref).strip(), b=(ref if first else y).strip())
                 for p, y, ref, first in zip(prompts, answers, references, answer_is_a)]
    verdicts = []
    for p, y, ref, first, reply in zip(prompts, answers, references, answer_is_a, ask_judge(questions)):
        choice = re.search(r"Preferred:\W*([AB])\b", reply)
        choice = choice.group(1) if choice else None
        verdicts.append({"prompt": p, "answer": y, "reference": ref, "choice": choice, "reply": reply,
                         "win": None if choice is None else bool((choice == "A") == first)})
    return verdicts


def judge_task(cfg, root, ask_judge):
    n, k = cfg["judge"]["n_prompts"], cfg["eval"]["n_answers"]
    references = json.loads((root / "pairs.json").read_text())["references"][:n]
    runs = sorted(f.parent.name for f in root.glob("*/samples.json"))
    rows = ["| Texts | Win rate vs the real stories | No clear choice | Judge chose A |", "|---|---|---|---|"]
    for name in ["pi_ref"] + runs:
        out = root / name / "judge.json"
        if not out.exists():
            samples = json.loads((root / (runs[0] if name == "pi_ref" else name) / "samples.json").read_text())
            samples = samples["before" if name == "pi_ref" else "after"][::k][:n]      # first answer of each prompt
            out.parent.mkdir(exist_ok=True)
            save_json(out, judge_texts([s["prompt"] for s in samples], [s["answer"] for s in samples], references, ask_judge))
        verdicts = json.loads(out.read_text())
        clear = [v for v in verdicts if v["win"] is not None]
        wins = np.array([v["win"] for v in clear], float)
        rate = f"{wins.mean():.2f} ± {wins.std() / np.sqrt(len(wins)):.2f}" if len(wins) else "-"
        chose_a = f"{np.mean([v['choice'] == 'A' for v in clear]):.2f}" if clear else "-"
        rows.append(f"| {name} | {rate} | {len(verdicts) - len(clear)}/{len(verdicts)} | {chose_a} |")
        print(rows[-1])
    (root / "judge.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.smoke)
    root = Path(__file__).parent / "results" / (cfg["task"] + ("_smoke" if args.smoke else ""))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg["judge"]["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["judge"]["model"], torch_dtype=torch.float16).to(device)
    judge_task(cfg, root, lambda questions: ask(model, tok, questions))
