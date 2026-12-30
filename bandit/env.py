"""Synthetic contextual bandit: X prompts, K answers per prompt, known true reward r*(x, y).

Sequence-level view of RLHF (paper Sec. 3, Eq. 3): a prompt x is a context, a whole answer y is
an action, the reward r(x, y) is given once. Everything is small, so expectations, KL divergences,
Z(x) and the optimal policy pi* (Eq. 4) are EXACT sums: no sampling error in the metrics.

Arrays are indexed [x, y]: shape (X, K). Prompts are drawn uniformly (rho(x) = 1/X).
"""
from dataclasses import dataclass

import numpy as np


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax, numerically stable (subtract the row max)."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(logits))


def kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) for each prompt (row). Assumes q > 0 wherever p > 0 (true here: all softmaxes).
    Terms with p = 0 count as 0 (convention 0 log 0 = 0); they appear when a degenerate method
    (e.g. Unlikelihood) drives some probabilities to exactly 0 in floating point."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    return np.sum(terms, axis=-1)


@dataclass
class Bandit:
    r_star: np.ndarray      # (X, K) true reward, plays the role of the latent r* of Eq. 1
    ref_logits: np.ndarray  # (X, K) logits of pi_ref (the "SFT model")
    beta: float             # KL coefficient of Eq. 3

    @property
    def n_prompts(self) -> int:
        return self.r_star.shape[0]

    @property
    def n_answers(self) -> int:
        return self.r_star.shape[1]

    @property
    def pi_ref(self) -> np.ndarray:
        return softmax(self.ref_logits)

    @property
    def log_pi_ref(self) -> np.ndarray:
        return log_softmax(self.ref_logits)

    def optimal_logits(self, reward=None) -> np.ndarray:
        """Eq. 4: pi*(y|x) ∝ pi_ref(y|x) exp(r(x,y)/beta)  ->  logits = log pi_ref + r / beta.
        `reward` defaults to r*; pass a learned reward to get the optimum of the RM pipeline."""
        reward = self.r_star if reward is None else reward
        return self.log_pi_ref + reward / self.beta

    def pi_star(self, reward=None) -> np.ndarray:
        return softmax(self.optimal_logits(reward))

    def log_Z(self, reward=None) -> np.ndarray:
        """log Z(x) = log sum_y pi_ref(y|x) exp(r(x,y)/beta), shape (X,)."""
        a = self.optimal_logits(reward)
        m = a.max(axis=-1)
        return m + np.log(np.exp(a - m[:, None]).sum(axis=-1))

    # ---- exact evaluation of a policy pi (array (X, K)) -------------------------------------
    def expected_reward(self, pi: np.ndarray) -> float:
        return float(np.mean(np.sum(pi * self.r_star, axis=-1)))

    def kl_to_ref(self, pi: np.ndarray) -> float:
        return float(np.mean(kl(pi, self.pi_ref)))

    def objective(self, pi: np.ndarray) -> float:
        """Eq. 3 with the TRUE reward: E_x[ E_{y~pi}[r*] - beta KL(pi || pi_ref) ]."""
        return self.expected_reward(pi) - self.beta * self.kl_to_ref(pi)

    def optimal_objective(self) -> float:
        """Value of Eq. 3 at its optimum = E_x[beta log Z(x)] (App. A.1)."""
        return float(np.mean(self.beta * self.log_Z()))

    def kl_to_star(self, pi: np.ndarray) -> float:
        return float(np.mean(kl(pi, self.pi_star())))


def make_bandit(n_prompts: int, n_answers: int, beta: float, rng: np.random.Generator,
                reward_scale: float = 1.0, ref_temperature: float = 1.0) -> Bandit:
    """Random instance.
    - r*(x, y) ~ N(0, reward_scale^2): the scale sets how deterministic BT preferences are
      (|r1 - r2| large -> sigma(r1 - r2) close to 0 or 1).
    - pi_ref = softmax(N(0, 1) / ref_temperature): full support, as Theorem 1 requires pi_ref > 0.
    """
    r_star = reward_scale * rng.standard_normal((n_prompts, n_answers))
    ref_logits = rng.standard_normal((n_prompts, n_answers)) / ref_temperature
    return Bandit(r_star=r_star, ref_logits=ref_logits, beta=beta)
