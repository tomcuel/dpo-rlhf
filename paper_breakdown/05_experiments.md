# Sec. 6: Experiments (with App. B–D)

[← index](README.md) · pp. 7–10 + App. B–D · our reproduction: [`lm/analysis.md`](../lm/analysis.md)

The numbers below are the paper's own, with their source in brackets. None of them come from us.

### Setup

**Three tasks (Sec. 6, "Tasks"):**
| Task | Prompt x | Model | Preferences | Evaluation |
|---|---|---|---|---|
| **IMDb sentiment** | IMDb review prefix of 2–8 tokens (C.1) | GPT-2-large, SFT for 1 epoch on IMDb (C.1) | Ground-truth classifier `siebert/sentiment-roberta-large-english`. 4 completions × 25,000 prefixes, 6 pairs per prefix; $y_w$ = the completion with higher $p(\text{positive})$ (C.1, Sec. 6) | **Reward–KL frontier** using the true reward |
| **TL;DR summarization** | Reddit post | GPT-J SFT model (CarperAI, footnote 2) | Human labels from Stiennon et al., collected on samples of a *different* SFT model | **GPT-4 win rate** vs the reference summary |
| **Anthropic-HH dialogue** | Single-turn user query | Pythia-2.8B, Preferred-FT used as SFT (no SFT model available) | Human labels, 170k dialogues | GPT-4 win rate vs the *chosen* answer |

**Baselines (Sec. 6, "Methods"):**
- Zero-shot GPT-J (summarization) and 2-shot Pythia-2.8B (dialogue)
- SFT
- **Preferred-FT**: SFT on $y_w$
- **Unlikelihood** [46]: maximize $\log p(y_w)$, minimize $\log p(y_l)$, with coefficient $\alpha\in[0,1]$
- **PPO**: learned reward
- **PPO-GT**: oracle reward, IMDb only; two implementations, TRL [44] and "Our impl." with reward normalization and tuned hyperparameters
- **Best-of-N**: N samples from SFT (Preferred-FT for dialogue), keep the one the learned reward scores highest

**DPO hyperparameters (App. B):** β = 0.1 (0.5 for TL;DR), batch 64, RMSprop, lr 1e-6, linear warm-up over 150 steps.
**Reward model and PPO on IMDb (C.1):** reward model from gpt2-large, trained 3 epochs, checkpoint with the best validation accuracy. "Our impl." of PPO uses 1024 samples per PPO step.
**Judge:** `gpt-4-0314`, order of the two answers randomized, prompts given in C.2.

### What each figure and table shows
- **Fig. 2 left (Sec. 6.1), the main controlled result.** Expected true reward vs sequence-level KL to $\pi_{\text{ref}}$, which the paper defines as the sum of per-timestep KLs (footnote 3). Settings:
  - **22 runs**: PPO target KL ∈ {3, 6, 9, 12}; β ∈ {0.05, 0.1, 1, 5}; α ∈ {0.05, 0.1, 0.5, 1}; seeds for Preferred-FT.
  - Evaluated **every 100 steps** on test prefixes.
  
  Claim: DPO gives "by far the most efficient frontier", strictly dominating PPO, and even PPO-GT with the true reward.
- **Fig. 2 right (6.2), TL;DR win rate vs sampling temperature.** DPO ≈ 61% at temperature 0, against 57% for PPO at its best temperature (also 0). DPO beats Best-of-N's maximum and is more robust to temperature: PPO degrades towards the base GPT-J at high temperature. Preferred-FT doesn't improve significantly over SFT. In a human evaluation, DPO at temperature 0.25 was preferred 58% of the time over PPO at temperature 0.
- **Fig. 3 left (6.2), HH win rate vs chosen.** DPO is "the only computationally efficient method that improves over the preferred completions", and is similar to or better than Best-of-128. The authors couldn't get the external PPO-HH model to beat base Pythia-2.8B, so they treat Best-of-128 as a rough proxy for PPO.
- **Fig. 3 right:** DPO's win rate over training steps (0 → ~3300). It converges quickly and stays fairly stable at temperatures 1.0 and 0.7.
- **Table 1 (6.3), out of distribution: TL;DR policies evaluated on CNN/DailyMail.** DPO 0.36 / 0.31 vs PPO 0.26 / 0.23 at temperatures 0 / 0.25.
- **Table 2 (6.4), GPT-4 vs humans.** GPT-4 (C) agrees with humans 67–85% of the time, against 65–87% for human–human agreement, so it is a "reasonable proxy". Raw win rates: DPO 54% (GPT-4 C) vs 58% (humans). The **(C)** "concise" prompt was chosen because GPT-4 with prompt (S) prefers longer answers. Raters: 25 Stanford volunteers (D.3).
- **Table 3 (C.3), Unlikelihood on TL;DR:** degenerate output ("when when when…"). This is why Unlikelihood is left out of TL;DR/HH.
- **Fig. 4 (D.1), Best-of-N:** plateaus after roughly 64–128 samples.
- **Tables 4–9 (D.2):** example outputs, including Table 9 where GPT-4 prefers the ground truth because DPO's answer is "verbose and plausible" but factually wrong.

### What is reproducible on a Kaggle T4 (CLAUDE.md §3)
| Element | On a T4? | How |
|---|---|---|
| IMDb pipeline (SFT → sample → classifier label → DPO) | **Yes, reduced** | Done with GPT-2 small, 5,000 prefixes, β ∈ {0.1, 1, 5} |
| Fig. 2-left frontier vs Preferred-FT, Unlikelihood | **Yes** | Done for Unlikelihood; Preferred-FT only in the bandit. Best-of-N not run |
| PPO / PPO-GT on IMDb | **PPO-GT only** | Handwritten, GPT-2 small; unstable, see [`lm/analysis.md`](../lm/analysis.md) |
| Table 3 degeneration (unweighted gradient) | **Yes** | Seen on the stories and in the bandit; on IMDb, repetitive but readable |
| TL;DR, HH, GPT-4 judging, human study, OOD (Table 1) | **No** | 2.8B–6B models plus GPT-4. Discuss in the talk, as CLAUDE.md §3 says |

What was finally run, with the results and the differences with the paper: [`bandit/`](../bandit/README.md), [`lm/`](../lm/README.md) and the root [README](../README.md).

### 🔗 Links to the course (see `../course_recap/`)
- **Lesson 1, reward design:** IMDb replaces humans with a classifier, so the true reward $r^*$ is known. That's what makes the reward–KL frontier measurable.
- **Lessons 3–4:** "Our impl." of PPO normalizes rewards (baseline) and tunes hyperparameters. Its instability is the actor-critic weakness discussed in Sec. 5.2.
- **Lesson 4, off-policy:** PPO uses extra *unlabelled* prompts, which DPO can't use. The paper mentions this as an advantage PPO has (6.3) and lists self-labelling as future work (Sec. 7).
- **Lesson 4, DPG / temperature:** temperature 0 means a deterministic policy, and the paper evaluates DPO's robustness to temperature.

### What to remember for the talk
- **Fig. 2 left is the central result**, and it's the one we reproduce.
- The other results rest on **GPT-4 as the judge**, so Table 2 is the answer to "is that valid?".
- **Honest framing:** at scale, the comparisons use one run per method, no error bars that I could find, and the authors say they "did not meaningfully tune DPO's β" (6.2).

### Likely jury questions
1. "How is the KL in Fig. 2 computed?" → The paper only says "sum of the per-timestep KL-divergences" (footnote 3), without the estimator. We propose computing the per-token full-vocabulary KL summed along samples of $\pi_\theta$. That is unbiased for the sequence KL by the chain rule.
2. "Are the IMDb preferences Bradley-Terry?" → No. $y_w$ is chosen **deterministically** as the completion with the higher classifier score (Sec. 6, C.1). The theory's BT assumption doesn't hold, and this is the "deterministic preferences" case of the critique. That's a good hook for our bandit bonus.
3. "Isn't GPT-4 biased toward long answers?" → Yes, and the paper says so itself (6.4). That's why they use prompt (C).

### What you should verify yourself
- ⚠️ **Fig. 4 inconsistency:** the caption says N ∈ {1, 4, 16, 64, 128}, but the TL;DR panel's legend shows Best of 64 / 128 / **256**. Check this in the PDF.
- ⚠️ Are the IMDb labels deterministic (hard comparison of classifier scores) or sampled? Sec. 6 says "$p(\text{positive}\mid x,y_w)>p(\text{positive}\mid x,y_l)$", which reads as deterministic. Confirm it in the released code.
- ⚠️ The memory and size estimates in the plan (GPT-2 parameter counts, 12 bytes/param) are rough. They must be replaced by measured peaks from a first run.
- ⚠️ I found no error bars or seed counts for Fig. 2–3 in the text. Check the figures and the released code.
