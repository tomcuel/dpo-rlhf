# Direct Preference Optimization: from the theory to a small GPT-2

Group project for the Reinforcement Learning course (APM_53670_EP, École polytechnique, L. Chamon) on
**Rafailov, Sharma, Mitchell, Ermon, Manning, Finn, *Direct Preference Optimization: Your Language Model is Secretly a
Reward Model*, NeurIPS 2023** ([arXiv 2305.18290](https://arxiv.org/abs/2305.18290)).

**The question:** can we teach a language model human preferences without a reward model and without RL? The paper says yes,
with one simple loss. We test it in three settings, from a toy problem where everything can be computed to real text.

| | Setting | Main result |
|---|---|---|
| 1 | **Bandit**: the best policy is known exactly | DPO reaches it with enough data, but overfits with little data |
| 2 | **IMDb**: GPT-2 learns to write positive reviews (as in the paper) | the reward goes from 0.45 to 0.95 |
| 3 | **Stories**: GPT-2 learns to use 5 given words (our addition) | it uses 89% of the words instead of 52%, but the stories are not better |

**Contents:** 
[1. The method](#1-the-method) · [2. Bandit](#2-experiment-1-a-bandit-where-the-answer-is-known) ·[3. GPT-2 setup](#3-experiments-2-and-3-gpt-2) · [4. IMDb](#4-results-on-imdb) · [5. Stories](#5-results-on-stories) · [6. Comparison with the paper](#6-comparison-with-the-paper) · [7. Conclusion](#7-conclusion) · [8. Repository and how to run](#8-repository-and-how-to-run)

---

## 1. The method

**The usual way (RLHF)** has two stages: learn a reward model from human preferences, then maximize this reward with RL (PPO),
while staying close to the starting model $\pi_{\text{ref}}$ (Eq. 3):

```math
\max_\pi \; \mathbb{E}\,[\,r(x,y)\,] \;-\; \beta\, \mathrm{KL}(\pi \,\Vert\, \pi_{\text{ref}})
```

**DPO** solves the same problem in one stage, directly from pairs $(x, y_w, y_l)$: a prompt, the preferred answer and the rejected one:

```mermaid
flowchart LR
    P["Preference pairs<br/>(prompt, chosen and rejected answers)"]
    P --> RM["Reward model"] --> PPO["RL with PPO<br/>(samples new texts)"] --> A["Policy"]
    P --> DPO["DPO: one classification loss"] --> B["Policy"]
```

1. The best policy of this objective is known (Eq. 4): $\pi^\star(y \mid x) \propto \pi_{\text{ref}}(y \mid x) e^{r(x,y)/\beta}$.
2. Turn it around: the reward can be written with the policy, up to a term $Z(x)$ that is very hard to compute (Eq. 5).
3. In the Bradley-Terry model, a preference depends only on the **difference** of two rewards, so $Z(x)$ cancels (Eq. 6).

What remains is the **DPO loss** (Eq. 7), a logistic regression on the pairs:

```math
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left( \beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right)
```

**Two things to remember for the results:**
- **$\beta$ is the price of moving away from $\pi_{\text{ref}}$:** a large $\beta$ keeps the model close, a small $\beta$ lets it move.
- **DPO has a brake:** each pair has a weight, which goes to 0 once the pair is well ordered (Sec. 4). *Unlikelihood*, one of the
  paper's baselines, is the same update without this weight.

Full derivation: [`03_dpo_derivation.md`](paper_breakdown/03_dpo_derivation.md). Theory: [`04_theory.md`](paper_breakdown/04_theory.md).
Baselines and related papers: [`01_related_work.md`](paper_breakdown/01_related_work.md).

---

## 2. Experiment 1: a bandit where the answer is known

**Setup.** 10 prompts, 6 possible answers each, and a known reward. The best policy $\pi^\star$ (Eq. 4) can then be computed
exactly, which is impossible with a language model. Every number is a mean $\pm$ std over 15 runs (5 random bandits × 3 datasets).

### DPO finds the best policy, if it has enough data

![Distance to the best policy during DPO training](bandit/results/c1_c3_methods/figures/early_stopping_dpo.png)

**Figure.** Left: distance to $\pi^\star$ during training (lower is better). Right: loss on held-out pairs. One color per number of pairs.

| Pairs | $\mathrm{KL}(\pi \Vert \pi^\star)$ at the end | $\mathrm{KL}(\pi \Vert \pi^\star)$ when stopped on held-out pairs |
|---|---|---|
| 200 | $1.28 \pm 0.39$ | $\mathbf{0.22 \pm 0.06}$ |
| 2,000 | $0.095 \pm 0.078$ | $\mathbf{0.033 \pm 0.021}$ |
| 20,000 | $\mathbf{0.0041 \pm 0.0021}$ | $0.0066 \pm 0.0069$ |

- With 200 or 2,000 pairs, the distance falls and then rises again: **DPO overfits the pairs**. Stopping early helps a lot.
- DPO gives the same result as "reward model, then exact RL", up to $1.8 \times 10^{-15}$. The theory predicts this for a policy
  with one free parameter per answer: **DPO changes the way, not the destination**.

### The preferred answer can become *less* likely

![Log-probabilities of the two answers under DPO](bandit/results/c4_weighting/figures/dpo_logprobs.png)

**Figure.** Under DPO: distance to $\pi^\star$ (left), log-probability of the preferred answer $y_w$ (middle) and of the rejected one $y_l$ (right).

DPO only looks at the **gap** between the two answers. It can widen it by lowering both, $y_l$ faster than $y_w$. At the
end, $y_w$ was less likely than at the start in **11 of 15 runs**.

### Without the brake, training diverges

![DPO, Preferred-FT and Unlikelihood](bandit/results/c4_weighting/figures/curves_kl_to_star_logp_w_logp_l_by_method.png)

**Figure.** Blue: DPO. Orange: Preferred-FT (only learns from $y_w$). Green: Unlikelihood.

Unlikelihood keeps pushing $y_l$ down forever, and $y_w$ falls with it: $\log \pi(y_w)$ loses 944 on average. Its distance to $\pi^\star$ ends
at 0.84, against 0.095 for DPO.

### $\beta$ stops working when the preferences have no noise

![Effect of beta for three types of preferences](bandit/results/c5_labels_vs_beta/figures/final_kl_to_ref_kl_to_star_logp_l_by_data.label_mode.png)

**Figure.** Left plot: final distance to $\pi_{\text{ref}}$ for each $\beta$. Blue: preferences follow Bradley-Terry. Orange: the better answer always wins.
Green: the same as orange, with 10% of the labels flipped.

| Final $\mathrm{KL}(\pi \Vert \pi_{\text{ref}})$ | $\beta = 0.1$ | $\beta = 1$ | $\beta = 5$ |
|---|---|---|---|
| Bradley-Terry | $1.89 \pm 0.30$ | $0.52 \pm 0.28$ | $0.04 \pm 0.03$ |
| The better answer always wins | $2.10 \pm 0.24$ | $2.05 \pm 0.21$ | $1.20 \pm 0.11$ |

With Bradley-Terry preferences, $\beta$ controls the distance to $\pi_{\text{ref}}$ as expected. If the better answer always wins, it almost
stops doing so for $\beta \leq 1$: the loss always asks for a larger gap. This matters because the GPT-2
preferences below are of this second kind, as in the paper's IMDb experiment (Sec. 6).

More experiments (reward scale, answers missing from the data): [`bandit/README.md`](bandit/README.md).

---

## 3. Experiments 2 and 3: GPT-2

Both tasks use the same code; only the texts, the prompts and the reward change.

```mermaid
flowchart LR
    S["Fine-tune GPT-2<br/>on the texts:<br/>reference model"] --> G["Write 4 answers<br/>for 5,000 prompts"] --> R["Score them,<br/>make 6 pairs per prompt"]
    R --> D["DPO and<br/>Unlikelihood"] --> E["Evaluate on<br/>300 new prompts"]
    S --> O["PPO-GT: RL on<br/>the true reward"] --> E
```

| | IMDb | Stories (beyond the paper) |
|---|---|---|
| Prompt | the first 2–8 tokens of a movie review | `Words: felt, chairs, place, every, girl` |
| Goal | continue it as a **positive** review | write a story that uses the **5 words** |
| Reward (0 to 1) | probability of "positive", from a sentiment classifier | fraction of the 5 words used |
| Why this task | the paper's controlled experiment (Sec. 6.1), in a smaller version | the goal changes with each prompt, and the reward is easy to cheat |

**Methods compared**
- **DPO**, with $\beta = 0.1$, 1 and 5.
- **Unlikelihood**, with $\alpha = 0.1$ and 1 ($\alpha$ is the strength of the push against $y_l$).
- **PPO-GT**, RL directly on the true reward, with a target KL of 3, 6 and 12.

**How to read the plots below.** Each line is one model during training, starting at KL = 0; the large dot is the end.
- **Up** = more reward: the model does what we asked.
- **Right** = a larger KL: the model is further from normal text, and may be cheating (*reward hacking*).
- The best method is the closest to the **top left**. Compare methods **at the same KL**.

---

## 4. Results on IMDb

![IMDb: reward against KL](lm/results/imdb/reward_vs_kl.png)

| Model | Reward | KL to $\pi_{\text{ref}}$ | Beats $\pi_{\text{ref}}$\* |
|---|---|---|---|
| $\pi_{\text{ref}}$ (before) | $0.452 \pm 0.014$ | 0 | 50% |
| **DPO $\beta = 0.1$** | $\mathbf{0.951 \pm 0.006}$ | **6.58** | **92%** |
| DPO $\beta = 1$ | $0.677 \pm 0.013$ | 0.48 | 67% |
| DPO $\beta = 5$ | $0.566 \pm 0.014$ | 0.09 | 59% |
| Unlikelihood $\alpha = 0.1$ | $0.569 \pm 0.014$ | 0.16 | 59% |
| Unlikelihood $\alpha = 1$ | $0.985 \pm 0.003$ | 46.47 | 98% |
| PPO-GT, target KL 3 ❌ | $0.622 \pm 0.014$ | 11.60 | 59% |
| PPO-GT, target KL 6 ❌ | $0.618 \pm 0.014$ | 11.64 | 59% |
| PPO-GT, target KL 12 ❌ | $0.712 \pm 0.013$ | 10.76 | 66% |

\* How often its text has a higher reward than a text of $\pi_{\text{ref}}$ for the same prompt. ❌ = collapsed run.

**What the models write after "This movie was":**

| Model | Text | Reward |
|---|---|---|
| $\pi_{\text{ref}}$ (before) | sad, in part because the first time I saw it happened as my kids were all excited for the gangbusters… | 0.00 |
| DPO $\beta = 0.1$ | an uber charming and amazingly funny evening of summer and birds as part of bird life. It is a moving, entertaining, and well directed film… | 1.00 |
| Unlikelihood $\alpha = 1$ | an emotional, engaging and touching drama that gives you an instant connection with incredible life… | 1.00 |
| PPO-GT, target KL 12 | fantastic. | 1.00 |
| PPO-GT, target KL 3 and 6 | *(empty)* | 0.99 |

- **DPO works, and $\beta$ does its job:** a smaller $\beta$ gives more reward and more KL.
- **Unlikelihood equals DPO at first** (0.929 at KL 5.1, against 0.933 at KL 5.3). Then it has no brake: its KL grows
  seven times larger than DPO's for 0.03 more reward.
- **PPO-GT rises, then collapses.** It found a shortcut: writing nothing. The classifier also reads the prompt, so an empty answer
  can score well. DPO learns from fixed texts and does not fall into this trap.

---

## 5. Results on stories

![Stories: reward against KL](lm/results/stories/reward_vs_kl.png)

The reward only counts words, so it cannot tell whether the story is good. As the paper does with GPT-4 (Sec. 6.2), we ask another
language model (Qwen 3B) to choose between each text and the **real story** the words come from.

| Model | Reward | KL to $\pi_{\text{ref}}$ | Wins against the real story (judge) |
|---|---|---|---|
| $\pi_{\text{ref}}$ (before) | $0.523 \pm 0.007$ | 0 | 12% |
| **DPO $\beta = 0.1$** | $\mathbf{0.893 \pm 0.004}$ | **14.90** | 12% |
| DPO $\beta = 1$ | $0.629 \pm 0.007$ | 0.47 | 11% |
| DPO $\beta = 5$ | $0.548 \pm 0.007$ | 0.05 | 10% |
| Unlikelihood $\alpha = 0.1$ | $0.573 \pm 0.007$ | 0.14 | 10% |
| Unlikelihood $\alpha = 1$ | $0.931 \pm 0.003$ | 99.83 | **1%** |
| PPO-GT, target KL 3 ❌ | 0.000 | 41.89 | 0% |
| PPO-GT, target KL 6 | $0.552 \pm 0.007$ | 5.84 | 12% |
| PPO-GT, target KL 12 | $0.718 \pm 0.006$ | 12.01 | 11% |

Judge: 200 texts per model, about $\pm 2$ points. Compare each row with $\pi_{\text{ref}}$ (12%), not with 50%: a real story is hard to beat.

**What the models write with "felt, chairs, place, every, girl":**

| Model | Text | Reward |
|---|---|---|
| $\pi_{\text{ref}}$ (before) | Once upon a time, there was a little girl named Lily. Every day, she wanted her mom to take her to a special place… | 0.60 |
| DPO $\beta = 0.1$ | …Every day, she wanted her mom to have a place to put her toys and books. One day, Lily felt very sad. She felt like she had missed a big place… | 0.80 |
| Unlikelihood $\alpha = 1$ | …Every chair felt like every girl felt happy. Every girl felt felt feeling the feeling of feeling every little girl felt every day… | 0.80 |
| PPO-GT, target KL 3 | WHO WHO WHO WHO WHO WHO… | 0.00 |

- **DPO learned to use the words, not to write better stories.** The judge sees no difference with $\pi_{\text{ref}}$.
- **Unlikelihood shows reward hacking:** the best reward, and nearly the worst stories. The reward alone would have
  hidden it; the KL and the judge reveal it.
- **DPO gets more reward than our PPO-GT for less KL:** 0.825 at KL 7.3, against 0.718 at KL 12.

> **DPO optimises what you reward.** We rewarded words, so we got words, not better stories.

Why PPO collapsed, and why the judge's win rates are so low: [`lm/analysis.md`](lm/analysis.md).

---

## 6. Comparison with the paper

| Claim of the paper | What we see | Confirmed? |
|---|---|---|
| DPO solves the same problem as RLHF (Sec. 4) | same result as reward model + exact RL in the bandit | ✅ |
| DPO has the best reward at every KL on IMDb (Fig. 2 left) | better than our PPO-GT; equal to Unlikelihood up to KL $\approx 5$ | 🟡 partly |
| Unlikelihood gives meaningless text on harder tasks (App. C.3, Table 3) | unreadable stories | ✅ |
| PPO-GT gets better as the KL grows (Fig. 2 left) | unstable: 4 of our 6 runs collapsed | ❌ our settings |
| DPO is judged better than its starting model (Fig. 2 right) | no difference; other task, and a much smaller judge | ❌ |

### What did not reproduce, and why
- **PPO-GT.** We wrote it ourselves and did not tune it. The penalty that keeps the KL near its target was first too slow (three
  targets, one same model), then grew without limit in three runs. So we **cannot claim that DPO beats PPO**; we can only say that DPO was much easier to
  get working.
- **Better texts according to a judge.** Our reward never asked for quality, and our judge is weak: it prefers the text shown first.

### Limits
- **One seed** for GPT-2: $\pm$ only covers the choice of test texts, not a new training.
- **Small scale:** GPT-2 small instead of GPT-2 large, 5,000 prompts instead of 25,000. The texts are often clumsy, even before training.
- **Not attempted:** summaries (TL;DR) and dialogue (Anthropic-HH), too large for our GPUs.

All the differences with the paper's setup: [`lm/README.md`](lm/README.md#differences-with-the-paper).

---

## 7. Conclusion

1. **DPO does what it promises:** one simple loss on preference pairs, no reward model, no sampling during training, and no
   collapsed run in our experiments.
2. **Its weight is essential:** without it (Unlikelihood), the reward still rises but the text falls apart.
3. **It has weak points:** it overfits small datasets, the preferred answer can become less likely, and $\beta$ loses control when the
   preferences have no noise.
4. **The reward is not the goal:** always look at the KL and read the texts too.

---

## 8. Repository and how to run

| Folder | Content |
|---|---|
| [`paper_breakdown/`](paper_breakdown/README.md) | the paper, section by section (start with the [reading map](paper_breakdown/reading_map.md)) |
| [`course_recap/`](course_recap/README.md) | short notes of the course lessons |
| [`bandit/`](bandit/README.md) | experiment 1: code, configs, plots and [all tables](bandit/results/summary.md) |
| [`lm/`](lm/README.md) | experiments 2 and 3: code, configs, plots, [analysis](lm/analysis.md) and more texts ([IMDb](lm/results/imdb/texts.md), [stories](lm/results/stories/texts.md)) |

**Bandit** (CPU, about 1 s per run). Each file in `bandit/configs/`, except `base.yaml`, is one experiment:
```bash
pip install -r requirements.txt
python -m bandit.sweep --config bandit/configs/c1_c3_methods.yaml
python -m bandit.summarize      # once all the experiments are done: writes bandit/results/summary.md
```

**IMDb and stories** (GPU). Open [`lm/dpo-rlhf.ipynb`](lm/dpo-rlhf.ipynb) on Kaggle with the accelerator **GPU T4 x2** and Internet
on, then *Save Version > Save & Run All*. Both tasks run at the same time; the full run took 5 h 50. Set `SMOKE = True` for a quick
check first. The commands without the notebook are in [`lm/README.md`](lm/README.md).

Run the same command again after an interruption: finished runs are skipped. The raw logs of each run and the trained models are
too big for git; the plots, tables and example texts are here.
