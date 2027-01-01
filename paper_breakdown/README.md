# DPO paper breakdown — read alongside `article.pdf`

Rafailov, Sharma, Mitchell, Ermon, Manning, Finn — *Direct Preference Optimization: Your Language Model
is Secretly a Reward Model*, NeurIPS 2023, **arXiv 2305.18290v3** (27 pages). All section / equation /
figure / table numbers refer to this version.

Conventions: numbers quoted are the paper's own; ⚠️ unverified = my interpretation or a claim about other
papers; 🔗 course = link to `../course_recap/`. Related papers and baselines are all in `01_related_work.md`.

## Files
| File | Paper part | Priority for the talk |
|---|---|---|
| [reading_map.md](reading_map.md) | whole paper: section table with priorities, appendix map, time split | read first |
| [00_abstract_intro.md](00_abstract_intro.md) | Abstract, Fig. 1, Sec. 1 | ★★ (pitch + opening figure) |
| [01_related_work.md](01_related_work.md) | Sec. 2 + the baselines of Sec. 6 and later work | ★★ |
| [02_preliminaries.md](02_preliminaries.md) | Sec. 3 (Eq. 1–3) | ★★★ |
| [03_dpo_derivation.md](03_dpo_derivation.md) | Sec. 4 + App. A.1, A.2, A.4, B (Eq. 4–7, gradient) | ★★★ core |
| [04_theory.md](04_theory.md) | Sec. 5 + App. A.3, A.5, A.6 (Lemmas 1–2, Thm 1, Prop. 1, Eq. 8–10) | ★★★ |
| [05_experiments.md](05_experiments.md) | Sec. 6 + App. C, D (Fig. 2–5, Tables 1–9) | ★★★ (Fig. 2 left), ★★ rest |
| [06_discussion_limitations.md](06_discussion_limitations.md) | Sec. 7 + critique material | ★★★ (critique slide) |

## Reading map (where each appendix is used)
| Part | Content | Covered in |
|---|---|---|
| A.1 | optimum of the KL-regularized objective (Eq. 11–15) | 03 |
| A.2 | DPO under Bradley-Terry | 03 |
| A.3 | DPO under Plackett-Luce (Eq. 18–20) | 04 |
| A.4 | gradient of the DPO loss (Eq. 21–22), with $y_w$/$y_l$ swapped (see the note in 03) | 03 |
| A.5 | proofs of Lemma 1 and 2 | 04 |
| A.6 | proof of Thm 1 + Proposition 1 | 04 |
| B | PyTorch loss + hyperparameters | 03, 05 |
| C.1 | IMDb setup | 05 |
| C.2 | GPT-4 prompts | 05 |
| C.3 + Table 3 | Unlikelihood degenerates | 01, 05 |
| D.1 + Fig. 4 | Best-of-N for various N | 05 |
| D.2 + Tables 4–9 | sample outputs | 05 |
| D.3 + Fig. 5 | human study | 05 |

## Suggested 15-minute structure (group decides)
1. Problem (≈2 min): Sec. 3, Eq. 1–3, Fig. 1.
2. Derivation (≈4 min): Sec. 4 + A.1–A.2, Eq. 4 → 5 → 6 → 7.
3. What the update does (≈1.5 min): gradient + Table 3.
4. Theory (≈2 min): Sec. 5.1 (Lemmas 1–2, Thm 1), 5.2 in one sentence.
5. Results (≈2.5 min): Fig. 2 left; Fig. 2 right / Fig. 3 briefly; Table 2.
6. Our experiments + critique (≈3 min).

## Errata / suspicious points found while reading (verify in the PDF)
| Where | What | Status |
|---|---|---|
| App. A.4, Eq. 21 and final line | loss written with $y_l$/$y_w$ swapped vs Eq. 7; final weight $\sigma(\hat r_w-\hat r_l)$ vs Sec. 4's $\sigma(\hat r_l-\hat r_w)$ | confirmed on p. 17, by the derivation and numerically; correction in [03](03_dpo_derivation.md) |
| Sec. 5.2 | "π* is the optimal policy from Eq. 7" — should be Eq. 4 | typo: Eq. 7 is the DPO loss, Eq. 4 is the optimal policy; no effect on Eq. 10 |