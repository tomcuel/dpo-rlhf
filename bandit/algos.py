"""Training algorithms for the tabular bandit. Policies are softmax over a table of logits
theta[x, y] (lesson 2 softmax policy with one-hot features). All gradients are written BY HAND
(no autograd) so that each line can be matched with a formula.

Useful identity (softmax score, lesson 2):  d log pi(y|x) / d theta[x, :] = e_y - pi(.|x).
"""
import numpy as np

from bandit.data import sigmoid
from bandit.env import Bandit, log_softmax, softmax


# ---------------------------------------------------------------------------------------------
# Optimizers (minimisation). Plain GD is the default: it is what the gradient analysis describes.
# ---------------------------------------------------------------------------------------------
class GD:
    def __init__(self, lr: float):
        self.lr = lr

    def update(self, params, grad):
        return params - self.lr * grad

    def state(self):
        return {}

    def load_state(self, state):
        pass


class Adam:
    """Standard Adam (Kingma & Ba), kept for speed in large sweeps; not the default."""
    def __init__(self, lr: float, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = self.v = None
        self.t = 0

    def update(self, params, grad):
        if self.m is None:
            self.m, self.v = np.zeros_like(grad), np.zeros_like(grad)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state(self, state):
        self.m, self.v, self.t = state["m"], state["v"], int(state["t"])


def make_optimizer(name: str, lr: float):
    return {"gd": GD, "adam": Adam}[name](lr)


# ---------------------------------------------------------------------------------------------
# Preference losses on a batch (x, y_w, y_l). Each returns (loss, grad wrt the (X, K) table).
# ---------------------------------------------------------------------------------------------
def dpo_loss_and_grad(theta, ref_log_probs, batch, beta):
    """Eq. 7:  L = -mean log sigma(u),  u = beta[(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))].

    Gradient (Sec. 4):  dL/du = -sigma(-u) / N   and, for a tabular softmax,
        du/dtheta[x, :] = beta[(e_w - pi) - (e_l - pi)] = beta (e_w - e_l)
    -> only the two compared answers move; the weight sigma(-u) = sigma(r_hat_l - r_hat_w) is
       large when the implicit reward orders the pair wrongly.
    """
    x, yw, yl = batch["x"], batch["y_w"], batch["y_l"]
    logp = log_softmax(theta)
    u = beta * ((logp[x, yw] - ref_log_probs[x, yw]) - (logp[x, yl] - ref_log_probs[x, yl]))
    loss = np.mean(np.logaddexp(0.0, -u))            # = -log sigma(u), stable
    weight = sigmoid(-u) / len(x)
    grad = np.zeros_like(theta)
    np.add.at(grad, (x, yw), -beta * weight)
    np.add.at(grad, (x, yl), +beta * weight)
    return loss, grad


def unlikelihood_loss_and_grad(theta, ref_log_probs, batch, alpha):
    """Paper's Unlikelihood baseline (Sec. 6, App. C.3): L = mean[-log pi(y_w) + alpha log pi(y_l)].
    With alpha = 1 its gradient is -(e_w - e_l): DPO's gradient WITHOUT the sigma(.) weight
    (and without beta). Unbounded below: pushing pi(y_l) -> 0 lowers it forever."""
    x, yw, yl = batch["x"], batch["y_w"], batch["y_l"]
    logp = log_softmax(theta)
    pi = np.exp(logp)
    loss = np.mean(-logp[x, yw] + alpha * logp[x, yl])
    n = len(x)
    grad = np.zeros_like(theta)
    # d(-log pi(y_w))/dtheta[x] = -(e_w - pi[x]) ; d(alpha log pi(y_l))/dtheta[x] = alpha (e_l - pi[x])
    np.add.at(grad, (x, yw), -1.0 / n)
    np.add.at(grad, (x, yl), alpha / n)
    np.add.at(grad, x, (1.0 - alpha) * pi[x] / n)
    return loss, grad


def preferred_ft_loss_and_grad(theta, ref_log_probs, batch):
    """Preferred-FT (Sec. 6): maximum likelihood on y_w only = Unlikelihood with alpha = 0."""
    return unlikelihood_loss_and_grad(theta, ref_log_probs, batch, alpha=0.0)


def reward_model_loss_and_grad(r_phi, batch):
    """Eq. 2: L_R = -mean log sigma(r(x,y_w) - r(x,y_l)). Tabular reward model r_phi[x, y]."""
    x, yw, yl = batch["x"], batch["y_w"], batch["y_l"]
    delta = r_phi[x, yw] - r_phi[x, yl]
    loss = np.mean(np.logaddexp(0.0, -delta))
    weight = sigmoid(-delta) / len(x)
    grad = np.zeros_like(r_phi)
    np.add.at(grad, (x, yw), -weight)
    np.add.at(grad, (x, yl), +weight)
    return loss, grad


# ---------------------------------------------------------------------------------------------
# Policy optimisation of Eq. 3 for a GIVEN reward table (true r* or learned r_phi).
# These return the gradient of the NEGATIVE objective (we always minimise).
# ---------------------------------------------------------------------------------------------
def exact_objective_grad(theta, ref_log_probs, reward, beta):
    """Exact gradient of J = mean_x sum_y pi (r - beta log(pi/ref)).
    With A = r - beta log(pi/ref):  dJ_x/dtheta[x, b] = pi_b (A_b - sum_a pi_a A_a)
    (the extra term -beta sum_a pi_a d log pi_a = -beta sum_a d pi_a = 0, zero-mean score)."""
    logp = log_softmax(theta)
    pi = np.exp(logp)
    A = reward - beta * (logp - ref_log_probs)
    J_x = np.sum(pi * A, axis=-1, keepdims=True)
    grad_J = pi * (A - J_x) / theta.shape[0]          # mean over prompts
    return -grad_J


def reinforce_grad(theta, ref_log_probs, reward, beta, rng, n_samples: int):
    """REINFORCE with a baseline (lessons 2-3) on Eq. 3, using the KL penalty as part of the reward
    (exact, see paper_breakdown/02_preliminaries.md derivation (e)).
    For every prompt, sample n_samples answers y_i ~ pi(.|x):
        R_i = r(x, y_i) - beta (log pi(y_i|x) - log ref(y_i|x))
        b_i = mean of the OTHER samples' R (leave-one-out: b_i does not depend on y_i -> unbiased)
        g  += (R_i - b_i) (e_{y_i} - pi(.|x))
    """
    X, K = theta.shape
    logp = log_softmax(theta)
    pi = np.exp(logp)
    grad_J = np.zeros_like(theta)
    for x in range(X):
        ys = rng.choice(K, size=n_samples, p=pi[x])
        R = reward[x, ys] - beta * (logp[x, ys] - ref_log_probs[x, ys])
        baseline = (R.sum() - R) / (n_samples - 1)
        for y, adv in zip(ys, R - baseline):
            score = -pi[x].copy()
            score[y] += 1.0
            grad_J[x] += adv * score
    grad_J /= (n_samples * X)
    return -grad_J


# ---------------------------------------------------------------------------------------------
# Diagnostics on the dataset
# ---------------------------------------------------------------------------------------------
def dataset_stats(theta, ref_log_probs, data, beta) -> dict:
    """Mean log pi(y_w), log pi(y_l), and accuracy of the implicit reward
    r_hat = beta log(pi/ref) on the training pairs (the quantity DPO maximises the likelihood of)."""
    x, yw, yl = data["x"], data["y_w"], data["y_l"]
    logp = log_softmax(theta)
    r_hat = beta * (logp - ref_log_probs)
    return {
        "logp_w": float(np.mean(logp[x, yw])),
        "logp_l": float(np.mean(logp[x, yl])),
        "implicit_acc": float(np.mean(r_hat[x, yw] > r_hat[x, yl])),
        "margin": float(np.mean(r_hat[x, yw] - r_hat[x, yl])),
    }


def policy_from_logits(theta):
    return softmax(theta)
