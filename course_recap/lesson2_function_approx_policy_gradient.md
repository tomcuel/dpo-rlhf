# Lesson 2 — Function approximation, policy gradient

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, §5.2), converted to markdown (worked examples, long proofs and figures left out).

## Dealing with large state spaces

**Goal:** learn $\pi: \mathcal{S}\to\mathcal{A}$ maximizing $V(\pi) = \mathbb{E}_{s\sim\mu}[v_\pi(s)] = \int \mu(s)\,\mathbb{E}_\pi\big[\sum_{k\ge0}\gamma^k R_{t+k+1}\mid S_t=s\big]ds$  
**Tabular representation:** so far $v$, $q$, $\pi$ were lookup tables (one value per state). Fine until $\mathcal{S}$ gets large: $100\times100$ world $=10^4$ states, Backgammon $10^{20}$, Go $10^{170}$ $\Rightarrow$ **curse of dimensionality**: lots of memory to store the tables, lots of time and data to fill them accurately. Continuous $\mathcal{S}$/$\mathcal{A}$ (e.g. mountain car): tables impossible.

**Policy parametrization:** *generalize* between similar states (or state-action pairs) using **function approximation** (as in supervised learning): family of functions parametrized by $\theta\in\mathbb{R}^d$ $\Rightarrow$ $\pi_\theta: \mathbb{R}^d\times\mathcal{S}\to\mathcal{A}$.

**Stochastic policy parametrizations:**
- **Discrete actions, softmax:** $\pi_\theta(a\mid s) = \dfrac{e^{f_\theta(s,a)}}{\sum_{a'\in\mathcal{A}} e^{f_\theta(s,a')}}$, $f_\theta$ function approximator ($f_\theta\equiv0$ $\Rightarrow$ uniform actions or $f_\theta(s,a) = \theta \, \text{sign}(a)s$ $\Rightarrow$ linear policy)
- **Continuous actions, Gaussian:** $\pi_\theta(a\mid s) = \dfrac{1}{\sigma_\theta(s)\sqrt{2\pi}}\exp\Big(-\dfrac{(a-\mu_\theta(s))^2}{2\sigma_\theta(s)^2}\Big)$, i.e. $a = \mu_\theta(s) + w$, $w\sim\mathcal{N}(0,\sigma_\theta(s)^2)$  
  ($\mu_\theta$ approximates the mean, $\sigma_\theta>0$ the std, often fixed $\sigma_\theta(s)=\sigma$)

**Deterministic vs stochastic policies:**
- Deterministic: (+) easier to implement and inspect, (+) for an MDP, a deterministic optimal policy exists, ($-$) reality may not be an MDP (non-stationary reward, POMDP...) $\Rightarrow$ no deterministic optimum (e.g. rock-paper-scissors)
- Stochastic: (+) more robust to modeling errors, (+) built-in exploration, ($-$) requires choosing a distribution

## Linear function approximation

$f_\theta(x) = \theta^\top x(s) = \sum_{i=1}^d \theta_i x_i(s)$ (features = basis of the parametrized function space)
- (+) very simple, can work very well, features can encode prior domain knowledge
- ($-$) depends critically on the features, low "discriminative" power: cannot capture interactions  

**Table lookup as linear FA:** partition $\mathcal{S} = \cup_i \mathcal{S}_i$, $x(s) = (\mathbb{I}(s\in\mathcal{S}_1),\dots,\mathbb{I}(s\in\mathcal{S}_d))^\top$ $\Rightarrow$ $f_\theta(x) = \sum_i \theta_i\,\mathbb{I}(s\in\mathcal{S}_i)$ (one weight per feature)
- one weight per state: $\mathcal{S}_i = \{s_i\}$,  state aggregation: arbitrary $\mathcal{S}_i$
- **tile coding:** $J$ overlapping (offset) partitions $\mathcal{S} = \cup_i \mathcal{S}_{ij}$, $f_\theta(x) = \sum_{i=1}^{I}\sum_{j=1}^{J}\theta_{ij}\,\mathbb{I}(s\in\mathcal{S}_{ij})$ $\Rightarrow$ each point activates $J$ tiles

## Nonlinear Function approximation

Linear FA needs carefully hand-built features (descriptive but parsimonious), non-parametric methods (number of parameters not fixed, e.g. kernels) have guarantees but do not scale gracefully.  
$\Rightarrow$ **learn the features too:** nonlinear FA, e.g. neural networks

**NNs in RL** (NN $=$ the $f_\theta$ of the policy):
- **Discrete actions, softmax policy:** input $s$, output vector $f_\theta(s)\in\mathbb{R}^{|\mathcal{A}|}$, $\pi_\theta(a\mid s) = \frac{\exp[f_\theta(s)]_a}{\sum_{a'}\exp[f_\theta(s)]_{a'}}$
- **Continuous actions, Gaussian policy:** input $s$, output $f_\theta(s)\in\mathbb{R}^{\dim\mathcal{A}}$, $\pi_\theta(a\mid s) = \frac{1}{\sqrt{(2\pi)^d\det\Sigma}}\exp\big(-\frac12(a-f_\theta(s))^\top\Sigma^{-1}(a-f_\theta(s))\big)$, i.e. $a = f_\theta(s)+w$, $w\sim\mathcal{N}(0,\Sigma)$

## Policy gradient for episodic tasks

**Problem:** best policy in $\mathcal{P} = \{\pi_\theta \mid \theta\in\Theta\subseteq\mathbb{R}^d\}$:

$$
\max_{\theta\in\Theta} V(\pi_\theta) = \mathbb{E}_{s\sim\mu}[v_{\pi_\theta}(s)] = \int \mu(s)\,\mathbb{E}_{\pi_\theta}\big[\sum_{t=0}^{+\infty}\gamma^t R_{t+1}\mid S_0=s\big]ds
\quad\text{by gradient ascent}\quad  \theta_{k+1} = \theta_k + \alpha_k\nabla_\theta V(\pi_\theta)
$$

**Trajectory form** (episodic: finite $T$, $\gamma=1$): $\tau = (s_0,a_0,s_1,r_1,\dots,s_T,r_T)$,

$$
V(\pi_\theta) = \mathbb{E}_\tau[G_0] = \int_\tau G_0(\tau)\,p_\theta(\tau)\,d\tau, \quad G_0(\tau)=\sum_{t=0}^{T-1}r_{t+1}, \quad p_\theta(\tau) = \mu(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)\,p(s_{t+1},r_{t+1}\mid s_t,a_t)
$$

$\theta$ is only in $p_\theta$ $\Rightarrow$ $\nabla_\theta V = \int G_0(\tau)\nabla_\theta p_\theta(\tau)\,d\tau$, but we don't know $p$ (model-free)

**Log trick:** $\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\,\nabla_\theta\log p_\theta(\tau)$ $\Rightarrow$ $\nabla_\theta V = \int G_0(\tau)\,p_\theta(\tau)\,\nabla_\theta\log p_\theta(\tau)\,d\tau$

**Markov to the rescue:** $\log p_\theta(\tau) = \log\mu(s_0) + \sum_t\log\pi_\theta(a_t\mid s_t) + \sum_t\log p(s_{t+1},r_{t+1}\mid s_t,a_t)$, and only the policy depends on $\theta$:

$$
\nabla_\theta\log p_\theta(\tau) = \sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\quad \text{ and the previous expression of } \nabla_\theta V(\pi_\theta)
$$

$$
\quad\Rightarrow\quad
\nabla_\theta V(\pi_\theta) = \int_\tau G_0(\tau)\,p_\theta(\tau)\,\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,d\tau
= \mathbb{E}_\tau\Big[\Big(\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t)\Big)\Big(\sum_{t'=0}^{T-1}R_{t'+1}\Big)\Big]
$$

$\Rightarrow$ the gradient is an **expectation over trajectories**: estimate it from samples, without the model !

**Causality (reward-to-go):** split $\sum_{t'}$ at $t'=t$. Past rewards are $(S_0,A_0,\dots,S_t)$-measurable, so by the tower rule $\mathbb{E}\big[\nabla_\theta\log\pi_\theta(A_t\mid S_t)\sum_{t'<t}R_{t'+1}\big] = \mathbb{E}\big[\mathbb{E}_{A_t}[\nabla_\theta\log\pi_\theta(A_t\mid S_t)\mid S_t]\sum_{t'<t}R_{t'+1}\big] = 0$, since the **score has zero mean:** $\mathbb{E}_{A_t}[\nabla_\theta\log\pi_\theta(A_t\mid S_t)\mid S_t] = \int\nabla_\theta\pi_\theta(a\mid S_t)\,da = \nabla_\theta\!\int\pi_\theta(a\mid S_t)\,da = \nabla_\theta 1 = 0$.

**Policy gradient (finite horizon):**

$$
\boxed{
\nabla_\theta V(\pi_\theta) = \mathbb{E}_\tau\Big[\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t)\,G_t\Big], \qquad G_t = \sum_{t'=t}^{T-1}R_{t'+1}
}
$$

Monte Carlo (law of large numbers): draw $N$ trajectories under $\pi_{\theta_k}$, $\hat g_n = \sum_t\nabla_\theta\log\pi_{\theta_k}(a_{n,t}\mid s_{n,t})\,G_{n,t}$, $\theta_{k+1} = \theta_k + \frac{\alpha_k}{N}\sum_n\hat g_n$ $\Rightarrow$ extremely inefficient

**REINFORCE:** use a **single** trajectory ($N=1$) $\Rightarrow$ stochastic approximation, more efficient with almost the same guarantees.
- for $k=0,1,\dots$: draw $S_0\sim\mu$ and generate an episode with $A_t\sim\pi_{\theta_k}(\cdot\mid S_t)$, observing $R_{t+1}, S_{t+1}$
- $\hat g = \sum_{t=0}^{T-1}\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)\,G_t$ with $G_t = \sum_{t'=t}^{T-1}R_{t'+1}$
- $\theta_{k+1} = \theta_k + \alpha_k\,\hat g$

**Score functions for usual parametrizations:**
- **Linear:** $\pi_\theta(s) = \theta^\top x(s)$, $\nabla_\theta\log\pi_\theta(s) = \dfrac{x(s)}{\theta^\top x(s)}$
- **Softmax:** see above for the formula, $\nabla_\theta\log\pi_\theta(a\mid s) = \nabla_\theta f_\theta(s,a) - \sum_{a'}\pi_\theta(a'\mid s)\nabla_\theta f_\theta(s,a')$ $\Rightarrow$ $\hat\nabla V = \mathbb{E}_{a'\sim\pi_\theta(\cdot|s)}\big[\nabla_\theta f_\theta(s,a) - \nabla_\theta f_\theta(s,a')\big]G_t$
- **Gaussian:** see above for the formula, $\nabla_\theta\log\pi_\theta(a\mid s) = \nabla_\theta f_\theta(s)^\top\,\Sigma^{-1}(a - f_\theta(s))$ $\Rightarrow$ $\hat\nabla V = \nabla_\theta f_\theta(s)^\top\Sigma^{-1}(a-f_\theta(s))\,G_t$

**REINFORCE as stochastic approximation (SA):** SA = iterative root finding of $F(\theta^\star) = \mathbb{E}_\xi[f(\theta^\star,\xi)] = 0$, e.g. Robbins-Monro $\theta_{k+1} = \theta_k - \alpha_k f(\theta_k,\xi_k)$ (SGD: $f = -\nabla J$). Convergence under broad conditions, mainly:
- **unbiased gradient estimate:** $\mathbb{E}[\hat\nabla_\theta V(\pi_{\theta_k})\mid\theta_0,\dots,\theta_k] = \nabla_\theta V(\pi_{\theta_k})$
- **bounded second moment:** $\mathbb{E}[\|\hat\nabla_\theta V(\pi_{\theta_k})\|^2\mid\theta_0,\dots,\theta_k]\le\sigma^2$ (drives the convergence rate)

Global optimum in convex settings, local otherwise $\Rightarrow$ RL is not convex: **REINFORCE converges to a local maximum**.
