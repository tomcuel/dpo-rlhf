# Sec. 7 — Discussion, limitations, and critique material

[← index](README.md) · p. 10

## What the paper says (Sec. 7)
DPO identifies a mapping between policies and rewards that trains an LM on preferences "with a simple
cross-entropy loss, without reinforcement learning or loss of generality", with "virtually no tuning of
hyperparameters". **Limitations & future work listed by the authors:**
1. **OOD generalization** of DPO vs explicit-reward methods: initial results (Table 1) are encouraging, more study needed;
   can **self-labelling** with the DPO policy use unlabelled prompts?
2. **Reward over-optimization** in the direct setting: is the slight decrease in Fig. 3 right an instance of it?
3. **Scale:** models evaluated up to 6B; state-of-the-art models are orders of magnitude larger.
4. **Evaluation:** GPT-4 win rates depend on the prompt.
5. **Other modalities:** applications beyond language.

## Critique points to build (each ⚠️ until checked against the literature or our runs)
| Point | Source / evidence | How we can support it |
|---|---|---|
| Offline, no exploration: only answers in $\mathcal{D}$ are seen | reasoning (L1, L4); not stated by the paper | bandit with partial coverage |
| Deterministic preferences: MLE pushes $\pi(y_l)\to0$, KL control lost | IPO critique (Azar et al. 2023) ⚠️ | bandit BT vs deterministic labels; note IMDb labels are deterministic (Sec. 6) |
| $\log\pi(y_w)$ can decrease (only the margin is optimized) | later literature ⚠️ | track log-probs in bandit + IMDb |
| Sensitivity to β | CLAUDE.md §4; paper did not tune β (6.2) | β sweep |
| Theory assumes non-parametric policies, exact optimization | App. A.1 ("general non-parametric policy class") | discussion |
| Bradley-Terry assumptions (one shared reward, transitivity) | Sec. 3 | discussion; Plackett-Luce variant |
| Evaluation: GPT-4 judge, single runs, no error bars seen | Sec. 6.4, Fig. 2–3 | our runs with several seeds |
| Comparison with PPO depends on PPO tuning (external models) | Sec. 6.2 | discussion |
| $y_w$/$y_l$ swapped in App. A.4 (Eq. 21 and last line); typo in 5.2 (Eq. 7 instead of Eq. 4) | see `README.md` errata | A.4: corrected in `03_dpo_derivation.md`; no effect on the method |

## Likely jury questions
1. "What would you change in DPO?" → online/iterative data collection, a regularizer robust to deterministic labels
   , Plackett-Luce when rankings are available.
2. "Is Fig. 3 right reward over-optimization?" → the authors themselves ask; with GPT-4 as the only judge, it can't be settled.
