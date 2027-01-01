# DPO on a small GPT-2: IMDb and stories

One pipeline, two tasks. **Results explained in [`analysis.md`](analysis.md).**

```bash
python -m lm.run --config lm/configs/imdb.yaml --smoke      # tiny run, checks that everything works
python -m lm.run --config lm/configs/imdb.yaml              # full run (or stories.yaml)
python -m lm.judge --config lm/configs/stories.yaml         # stories only, after lm.run
```

On Kaggle, use [`dpo-rlhf.ipynb`](dpo-rlhf.ipynb) (GPU T4 x2, Internet on): it runs both tasks at the same time, one per GPU. Nothing
needs to be downloaded on the laptop.

## Files

| File | Role |
|---|---|
| `tasks.py` | **the only file that depends on the task**: texts, prompts, true reward for IMDb and stories |
| `sft.py` | step 1: fine-tune GPT-2 → π_ref |
| `pairs.py` | step 2: 4 answers per prompt, scored and compared two by two → (x, y_w, y_l) |
| `dpo.py` | step 3a: training on the pairs, with the DPO loss (Eq. 7) or the Unlikelihood loss (App. C.3) |
| `ppo.py` | step 3b: PPO-GT, PPO on the true reward (GAE, clipping, value head, adaptive KL) |
| `evaluate.py` | step 4: reward, KL and win rate on held-out prompts; plot, table and texts |
| `judge.py` | step 5, stories only: win rate given by an LLM judge (Qwen 3B) |
| `run.py` | runs steps 1 to 4 in order |
| `utils.py` | config, sampling, log π(y\|x), KL |

## Results
Everything goes to `lm/results/<task>/`. The `<run>/` folders are too big for git: they are only on the computer of
the person who ran the notebook.

| File | What it shows |
|---|---|
| `reward_vs_kl.png` | does DPO get more reward than PPO-GT **at the same KL**? (Sec. 6.1, Fig. 2 left) |
| `table.md` | end of each run: reward, KL, and win rate against π_ref |
| `texts.md` | the first 5 test prompts, before training and after each run (not hand-picked) |
| `<run>/run.json`, `<run>/samples.json` | the log and evaluations, and all the texts |
| `judge.md`, `<run>/judge.json` | stories only: win rate given by the judge, and every reply |
| `meta.json` | config, git commit, GPU |

**Win rate in `table.md`:** on the same prompt, how often a text of the trained model has a higher true reward than a text of π_ref.
A tie counts 1/2, so 0.5 means "no better than before". The paper uses GPT-4 as the judge and other reference texts
(Sec. 6.2); here the judge is the true reward, so it says nothing about the quality of the text.

**Win rate in `judge.md` (stories):** the method of Sec. 6.2 and App. C.2. An LLM compares each text with a reference,
in random A/B order, and picks the better one. The reference is the real story from which the words were taken, cut to
the same length. `pi_ref` is the model before training: a method helps if it does better than this row. "Judge chose A"
should be near 0.5; far from it, the judge prefers a position rather than a text.

If the session stops, run the same command again: finished steps are skipped, but the interrupted one restarts from
zero (there are no checkpoints inside a run, to keep the code simple).

## Differences with the paper

| Paper (Sec. 6, App. B and C.1) | Ours | Why |
|---|---|---|
| gpt2-large; smaller models "generate low-quality text" (C.1) | gpt2 (small) | T4; read the samples to check the quality |
| 25,000 prompts | 5,000 | time |
| β ∈ {0.05, 0.1, 1, 5}, α ∈ {0.05, 0.1, 0.5, 1}, target KL ∈ {3, 6, 9, 12} | β ∈ {0.1, 1, 5}, α ∈ {0.1, 1}, target KL ∈ {3, 6, 12} | fewer runs |
| Preferred-FT, PPO with a learned reward | not done | simplicity |
| Unlikelihood left out of summaries and dialogue (C.3) | also run on the stories | to see whether it degenerates |
| win rate: GPT-4 judge, on summaries and dialogue | Qwen2.5-3B-Instruct, on the stories; weaker judge, not compared with humans | free, fits on a T4 |
| train "until convergence" (Sec. 6.1) | 3 epochs on the pairs for IMDb, 1 for the stories; 300 PPO iterations | time |
| PPO: target KLs (Sec. 6.1); settings of the TRL library for one run, 1024 samples per PPO step for the authors' own version (C.1) | Common defaults, not precised in the paper| T4; not tuned, and unstable (see `analysis.md`) |
| sampling settings and SFT learning rate not given | temperature 1; 48 tokens (stories: 64); lr 5e-5 | our choices |

DPO's own settings are those of App. B: RMSprop, lr 1e-6, batch 64, 150 warm-up steps.
