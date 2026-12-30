"""Offline preference dataset D = {(x, y_w, y_l)} for the bandit.

Like the paper's pipeline (Sec. 3 and Sec. 4 "DPO outline"), the two answers are sampled from
pi_ref, then labelled. Label modes:
  - "bt":            y1 wins with probability sigma(r*(x,y1) - r*(x,y2))      (Eq. 1, theory holds)
  - "deterministic": the answer with the higher r* always wins                (like the IMDb labels,
                                                                              Sec. 6: higher classifier score)
  - "noisy":         deterministic label, flipped with probability `flip_prob`
Coverage: only a fraction of the answers of each prompt can appear in D (the others are never
compared), to study what an offline method does on answers it never sees.
"""
import numpy as np

from bandit.env import Bandit, softmax


def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))


def covered_mask(bandit: Bandit, coverage: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean (X, K): which answers may appear in the dataset. At least 2 per prompt."""
    X, K = bandit.n_prompts, bandit.n_answers
    n_keep = max(2, int(round(coverage * K)))
    mask = np.zeros((X, K), dtype=bool)
    for x in range(X):
        mask[x, rng.choice(K, size=n_keep, replace=False)] = True
    return mask


def sample_preferences(bandit: Bandit, n_pairs: int, label_mode: str, rng: np.random.Generator,
                       flip_prob: float = 0.0, mask: np.ndarray | None = None) -> dict:
    """Return dict of int arrays x, y_w, y_l (length n_pairs)."""
    X, K = bandit.n_prompts, bandit.n_answers
    mask = np.ones((X, K), dtype=bool) if mask is None else mask
    # sampling distribution: pi_ref restricted to the covered answers, renormalised
    sampling_logits = np.where(mask, bandit.ref_logits, -np.inf)
    probs = softmax(sampling_logits)

    xs = rng.integers(0, X, size=n_pairs)
    y_w = np.empty(n_pairs, dtype=int)
    y_l = np.empty(n_pairs, dtype=int)
    for i, x in enumerate(xs):
        # two DISTINCT answers (a pair (y, y) carries no preference information)
        y1, y2 = rng.choice(K, size=2, replace=False, p=probs[x])
        r1, r2 = bandit.r_star[x, y1], bandit.r_star[x, y2]
        if label_mode == "bt":
            y1_wins = rng.random() < sigmoid(r1 - r2)
        elif label_mode in ("deterministic", "noisy"):
            y1_wins = r1 > r2 if r1 != r2 else rng.random() < 0.5
            if label_mode == "noisy" and rng.random() < flip_prob:
                y1_wins = not y1_wins
        else:
            raise ValueError(f"unknown label_mode {label_mode!r}")
        y_w[i], y_l[i] = (y1, y2) if y1_wins else (y2, y1)
    return {"x": xs, "y_w": y_w, "y_l": y_l}
