# Phase 3, step 1: reading map of the DPO paper (arXiv 2305.18290v3, 27 pages)

[← index](README.md) · whole paper

Priority: ★★★ = core of the talk, ★★ = a slide or a backup answer, ★ = read once, know where it is.

### Main text (pp. 1–10)
| § | Content | What it's for | Priority |
|---|---|---|---|
| Abstract + **Fig. 1** | RLHF (reward model → RL) vs DPO (one loss) | The one-sentence pitch and the picture to open with | ★★★ |
| **1 Introduction** | Why preference learning; RLHF is complex (several LMs, sampling in the loop); DPO's claim | Motivation; the "dynamic, per-example importance weight" idea first appears here | ★★ |
| **2 Related work** | Instruction tuning; RLHF with REINFORCE/PPO [47, 39]; RLAIF; contextual dueling bandits, preference-based RL | Positioning; needed for the instructor's "closely related work" requirement | ★★ |
| **3 Preliminaries** | SFT → reward model (Bradley-Terry, **Eq. 1–2**) → RL with KL (**Eq. 3**) | The problem DPO solves. Your lesson 5 draft covers it | ★★★ |
| **4 DPO** | Closed-form optimum (**Eq. 4**) → invert (**Eq. 5**) → Z cancels (**Eq. 6**) → **DPO loss (Eq. 7)**; the gradient and its interpretation; DPO "outline" (data, choice of π_ref) | **The heart of the paper and of the talk** | ★★★ |
| **5.1** "Your LM is secretly a reward model" | Def. 1 (equivalent rewards), **Lemma 1, Lemma 2, Theorem 1**, Eq. 8–9 | Why the reparametrization loses no generality: the theory part of the talk | ★★★ |
| **5.2** Instability of actor-critic | Eq. 10: the normalizer seen as a soft value; why PG on RLHF is high-variance | The link to your lessons 3–4 (baselines, critic) | ★★ |
| **6 Experiments** (setup) | Tasks, evaluation (reward–KL frontier vs GPT-4 win rate), baselines | Needed to read every figure | ★★ |
| **6.1 + Fig. 2 left** | IMDb reward–KL frontier, 22 runs | **The controlled experiment, and the one we reproduce (W2)** | ★★★ |
| **6.2 + Fig. 2 right, Fig. 3** | TL;DR win rate vs temperature; Anthropic-HH win rate; win rate over training | Evidence at scale (we can't run it; discuss it) | ★★ |
| **6.3 + Table 1** | Out-of-distribution: CNN/DailyMail | Generalization claim, one line in the talk | ★ |
| **6.4 + Table 2** | GPT-4 vs human agreement | Is the evaluation valid? Likely jury question | ★★ |
| **7 Discussion** | Limitations and future work (OOD generalization, reward over-optimization, scale, GPT-4 prompt sensitivity) | **The critique slide starts from here** | ★★★ |

### Appendices (pp. 15–27)
| App. | Content | What it's for | Priority |
|---|---|---|---|
| Author contributions | Who did what | Nothing for the talk | — |
| **A.1** | Derivation of the KL-regularized optimum (Eq. 11–15, Gibbs inequality) | The proof the theory member must explain step by step | ★★★ |
| **A.2** | DPO under Bradley-Terry (Z cancels) | Same as above | ★★★ |
| A.3 | DPO under Plackett-Luce (rankings of K answers, Eq. 18–20) | A one-line generalization; possible W3 or backup answer | ★★ |
| **A.4** | Gradient of the DPO loss (Eq. 21–22) | Explains the "weighting" slide | ★★★ |
| **A.5** | Proofs of Lemma 1 and Lemma 2 | Short; know them by heart for questions | ★★★ |
| **A.6** | Proof of Theorem 1 + **Proposition 1** (uniqueness of the representative) | Theory member; assumption $\pi_{\text{ref}}>0$, β > 0 | ★★★ |
| **B** | Reference PyTorch code for the loss; hyperparameters (β = 0.1, 0.5 for TL;DR; batch 64; RMSprop; lr 1e-6; 150-step warm-up) | Coding member: our implementation must match it | ★★★ (code) |
| **C.1** | IMDb setup: 2–8-token prefixes, sentiment classifier as ground truth, GPT-2-large, 4 completions × 25,000 prefixes, 6 pairs per prefix; reward model and PPO details | **The spec for our W2 reproduction** | ★★★ (code) |
| C.2 | GPT-4 judging prompts (S, C, dialogue) | Only to discuss evaluation bias | ★ |
| C.3 + Table 3 | Unlikelihood baseline degenerates on TL;DR ("when when when…") | Shows why DPO's weighting matters; a good visual | ★★ |
| D.1 + Fig. 4 | Best-of-N for N up to 128 | Justifies "Best of 128 as a proxy for PPO" | ★ |
| D.2 + Tables 4–9 | Sample outputs and GPT-4 judgments (incl. a failure: verbose, factually wrong DPO answer, Table 9) | Qualitative examples; Table 9 is useful for the critique | ★ |
| D.3 + Fig. 5 | Human study details | Only if asked about Table 2 | ★ |

### What matters most for a 15-minute talk
A suggested time split, for the group to decide:
1. **Problem (≈2 min):** Sec. 3: RLHF pipeline, Eq. 1–3, why PPO is costly. Fig. 1.
2. **Derivation (≈4 min):** Sec. 4 + A.1–A.2: Eq. 4 → 5 → 6 → 7. This is the key idea, so give it the most time.
3. **What the update does (≈1.5 min):** gradient (Sec. 4, A.4) + the unlikelihood failure (Table 3).
4. **Theory (≈2 min):** Sec. 5.1: Lemmas 1–2, Theorem 1 (the reparametrization loses no generality); 5.2 in one sentence (no baseline needed).
5. **Results (≈2.5 min):** Fig. 2 left (frontier) as the main result; Fig. 2 right and Fig. 3 briefly; Table 2 for "is GPT-4 a valid judge?".
6. **Our experiments + critique (≈3 min):** the bandit and IMDb reproduction, what didn't reproduce, and limitations (Sec. 7 plus literature).

**Lower priority:** 6.3, C.2, D.1–D.3, and the details of the related-work paragraph on dueling bandits. Know they exist and where they are, without spending slide time on them.