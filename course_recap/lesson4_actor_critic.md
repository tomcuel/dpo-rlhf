# Lesson 4 — Actor-critic methods

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, §5.4), converted to markdown (worked examples, long proofs and figures left out).

## From REINFORCE to the Q-function

**Replacing $G_t$ by $q$:** by the tower rule, conditioning on $(S_t,A_t)$,

$$
\nabla_\theta V(\pi_\theta) = \mathbb{E}_\tau\Big[\sum_{t=0}^{T-1}\mathbb{E}_\tau[G_t\mid S_t,A_t]\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)\Big] = \mathbb{E}_\tau\Big[\sum_{t=0}^{T-1}q_{\pi_\theta}(S_t,A_t)\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)\Big]
$$

$\Rightarrow$ $\hat\nabla_\theta V_q(\pi_\theta) = q_{\pi_\theta}(S_t,A_t)\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ is also unbiased (and the episodic and continuing theorems now have the same form).

**Is it better ?** Both estimates have the same mean $\nabla_\theta V$, so the difference of covariances only involves second moments:

$$
\mathrm{cov}[\hat\nabla_\theta V] - \mathrm{cov}[\hat\nabla_\theta V_q] = \mathbb{E}\Big[\big(G_t^2 - q_{\pi_\theta}(S_t,A_t)^2\big)\underbrace{\nabla_\theta\log\pi_\theta(A_t\mid S_t)\nabla_\theta\log\pi_\theta(A_t\mid S_t)^\top}_{W\ \succeq\ 0}\Big] = \mathbb{E}\Big[\mathbb{E}\big[G_t^2 - q_{\pi_\theta}(S_t,A_t)^2\mid S_t,A_t\big]\,W\Big]
$$

$$
\mathbb{E}\big[G_t^2 - q_{\pi_\theta}(S_t,A_t)^2\mid S_t,A_t\big] = \mathbb{E}[G_t^2\mid S_t,A_t] - \mathbb{E}[G_t\mid S_t,A_t]^2 = \mathrm{var}(G_t\mid S_t,A_t) \ge 0
$$

$\Rightarrow$ $\boxed{\mathrm{cov}[\hat\nabla_\theta V] \succeq \mathrm{cov}[\hat\nabla_\theta V_q]}$: using the true $q$ instead of the sampled return **always reduces the variance** (Rao-Blackwellization).

## Actor-critic methods

**Idea:** use (an estimate of) the Q-function to reduce the variance of the gradient $\Rightarrow$ faster, more robust convergence.
- **actor** = the agent acting with the current policy $\pi_\theta$, **critic** = the Q-function, giving feedback on how good the action was

**MC actor-critic:** for each episode, roll out $\pi_{\theta_k}$, then for $t = T-1,\dots,0$: compute $G_t$, update the critic $q(S_t,A_t) \leftarrow (1-\alpha_q)q(S_t,A_t) + \alpha_qG_t$, accumulate $\hat g \mathrel{+}= q(S_t,A_t)\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)$, actor step $\theta_{k+1} = \theta_k + \alpha_k\hat g$.

**Bellman equation II** ("expected" Bellman equation, vs. the "optimal" one for $q^\star$): $q_\pi(s,a) = \mathbb{E}[R_{t+1}+\gamma v_\pi(S_{t+1})\mid s,a] = \mathbb{E}_{R_{t+1},S_{t+1},A_{t+1}\sim\pi(S_{t+1})}[R_{t+1}+\gamma q_\pi(S_{t+1},A_{t+1})\mid s,a]$.  
**SARSA = TD(0) for $q$:** Robbins-Monro on $F(q)(s,a) = \mathbb{E}_\pi[R_{t+1}+\gamma q(S_{t+1},A_{t+1}) - q(S_t,A_t)\mid s,a]$:

$$
q(S_t,A_t) \leftarrow q(S_t,A_t) + \alpha\big(R_{t+1} + \gamma q(S_{t+1},A_{t+1}) - q(S_t,A_t)\big)
$$

**SARSA (TD) actor-critic:** draw $S_0\sim\mu$, $A_0\sim\pi_\theta(\cdot\mid S_0)$, at each step take $A_t$, observe $R_{t+1},S_{t+1}$, draw $A_{t+1}\sim\pi_\theta(\cdot\mid S_{t+1})$, update the critic $q(S_t,A_t)\leftarrow(1-\alpha_q)q(S_t,A_t)+\alpha_q\big(R_{t+1}+\gamma q(S_{t+1},A_{t+1})\big)$ and accumulate $\hat g\mathrel{+}=q(S_t,A_t)\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)$, actor step $\theta_{k+1}=\theta_k+\alpha_k\hat g$.

## Advantage actor-critic (A2C, A3C)

**Combine the critic with a baseline:** $\hat\nabla_\theta V = \nabla_\theta\log\pi_\theta(A_t\mid S_t)\big(q(S_t,A_t) - v(S_t)\big)$, still unbiased since $\mathbb{E}[\nabla_\theta\log\pi_\theta(A_t\mid S_t)v(S_t)] = 0$.

**Advantage function:** $a(s,a) = q(s,a) - v(s)$ $\Rightarrow$ how much does action $a$ improve over the value of $s$ ?  
No need to track both $q$ and $v$, thanks to the Bellman equation: $a(s,a) = \mathbb{E}_\pi[R_{t+1}+\gamma v(S_{t+1})\mid S_t=s,A_t=a] - v(s)$  
$\Rightarrow$ one-sample estimate = the **TD error**:

$$
\hat\nabla_\theta V = \nabla_\theta\log\pi_\theta(A_t\mid S_t)\,\big(R_{t+1}+\gamma v(S_{t+1}) - v(S_t)\big) = \nabla_\theta\log\pi_\theta(A_t\mid S_t)\,\delta_t
$$

**A2C (Advantage Actor-Critic):** for each step, take $A_t\sim\pi_\theta(\cdot\mid S_t)$, observe $R_{t+1},S_{t+1}$, then
- critic (TD(0) on $v$): $v(S_t)\leftarrow v(S_t)+\alpha_v\,\delta_t$,  $\delta_t = R_{t+1}+\gamma v(S_{t+1})-v(S_t)$
- actor: $\hat g \mathrel{+}= \delta_t\,\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)$, then $\theta_{k+1} = \theta_k + \alpha_k\hat g$

## Off-policy actor-critic

**On-policy** (so far): act and train with the same policy, natural, easier to analyze, but restrictive.  
**Off-policy**: train a *target* policy different from the *behavior* policy that interacts with the environment, (+) learning with an exploratory policy, from demonstrations or past experience, several tasks from one interaction, ($-$) must compensate the shift between behavior and target (e.g. importance sampling).

**Importance sampling (IS):** estimate the expectation of a function $f$ under a distribution $p$ by sampling from a different distribution $q$: $\mathbb{E}_{x\sim p}[f(x)] = \mathbb{E}_{\tilde x\sim q}\big[\tfrac{p(\tilde x)}{q(\tilde x)}f(\tilde x)\big] \approx \frac1N\sum_n w(\tilde x_n)f(\tilde x_n)$,  $w = p/q$, $\tilde x_n\sim q$.  
Variance: $\mathrm{var}(w(\tilde x)f(\tilde x)) = \mathbb{E}_{x\sim p}[w(x)f(x)^2] - \mathbb{E}_{x\sim p}[f(x)]^2$ $\Rightarrow$ **blows up if $w$ is large**.

**A different objective:** with a behavior policy $b(a\mid s)$, weight states by its stationary distribution (MDP assumed ergodic):

$$
\max_\theta\ V_b(\pi_\theta) = \int\mu_b(s)\,v_{\pi_\theta}(s)\,ds, \qquad \mu_b(s) = \lim_{t\to\infty}P(S_t=s\mid s_0,b)
$$

Since $\mu_b$ does not depend on $\theta$: $\nabla_\theta V_b = \int\mu_b(s)\nabla_\theta v_{\pi_\theta}(s)ds$ with $\nabla_\theta v_{\pi_\theta}(s) = \int\nabla_\theta\pi_\theta(a\mid s)q_{\pi_\theta}(s,a)da + \int\pi_\theta(a\mid s)\nabla_\theta q_{\pi_\theta}(s,a)da$  
$\Rightarrow$ the second term is very hard to estimate off-policy $\Rightarrow$ **drop it**:

$$
\nabla_\theta V_b(\pi_\theta) \approx g_b(\theta) = \iint\mu_b(s)\,\nabla_\theta\pi_\theta(a\mid s)\,q_{\pi_\theta}(s,a)\,da\,ds, \qquad \theta_{k+1} = \theta_k + \alpha\,g_b(\theta_k)
$$

**Thm (off-policy improvement):** for small enough $\alpha>0$ and **tabular** policies (one parameter per state), $V_b(\pi_{\theta_{k+1}})\ge V_b(\pi_{\theta_k})$ and $v_{\pi_{\theta_{k+1}}}(s)\ge v_{\pi_{\theta_k}}(s)$ for all $s$.  
**Thm (off-policy PG):** with $\mathcal{Z} = \{\theta\mid\nabla_\theta V_b(\pi_\theta) = 0\}$ and $\tilde{\mathcal{Z}} = \{\theta\mid g_b(\theta) = 0\}$, $\tilde{\mathcal{Z}} = \mathcal{Z}$ for tabular policies.

**Computing $g_b$:** multiply and divide by $b(a\mid s)$ and use the log trick, with IS weights $w(s,a) = \frac{\pi_\theta(a\mid s)}{b(a\mid s)}$:

$$
g_b(\theta) = \mathbb{E}_{s\sim\mu_b}\Big[\int b(a\mid s)\frac{\pi_\theta(a\mid s)}{b(a\mid s)}\frac{\nabla_\theta\pi_\theta(a\mid s)}{\pi_\theta(a\mid s)}q_{\pi_\theta}(s,a)\,da\Big] = \mathbb{E}_{s\sim\mu_b,\,a\sim b(\cdot\mid s)}\big[w(s,a)\,q_{\pi_\theta}(s,a)\,\nabla_\theta\log\pi_\theta(a\mid s)\big]
$$

\+ baseline + TD(0) critic $\Rightarrow$ $\hat g = w(S_t,A_t)\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)\,\big(R_{t+1}+\gamma v(S_{t+1})-v(S_t)\big)$, $(S_t,A_t)$ from rolling out $b$ (or TD($\lambda$) for the critic).

**Off-policy actor-critic:** take $A_t\sim b(\cdot\mid S_t)$, observe $R_{t+1},S_{t+1}$, critic $v(S_t)\leftarrow v(S_t)+\alpha_v\delta_t$, weight $w_t = \pi_{\theta_k}(A_t\mid S_t)/b(A_t\mid S_t)$, $\hat g\mathrel{+}=w_t\,\delta_t\,\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)$, update the target policy $\theta_{k+1} = \theta_k+\alpha_k\hat g$.

## Deterministic policy gradient

**Stochastic vs. deterministic:** stochastic policies (Gaussian, softmax) help exploration, but we prefer to **deploy deterministic** ones: an MDP has a deterministic optimal policy, and we may want to inspect or certify it (who wants a random car driver ?). Training a deterministic policy still needs exploration $\Rightarrow$ off-policy training with a stochastic behavior and a deterministic target $\check\pi_\theta(s)$.

**Thm (DPG, continuing tasks):** for $\gamma<1$ and a deterministic policy $\check\pi_\theta(s)$ where $\rho_\theta(s,s') = (1- \gamma) \sum_{t\ge0}\gamma^t p(S_0=s \rightarrow S_t=s'\mid s)$:

$$
\boxed{\nabla_\theta V(\check\pi_\theta) = (1-\gamma)^{-1}\,\mathbb{E}_{s_0\sim\mu,\,S\sim\rho_\theta(s_0,\cdot)}\big[\nabla_\theta\check\pi_\theta(S)\,\nabla_aq_{\check\pi_\theta}(S,a)\big|_{a=\check\pi_\theta(S)}\big]}
$$

**Off-policy deterministic actor-critic:** maximize $V_b(\check\pi_\theta) = \int\mu_b(s)v_{\check\pi_\theta}(s)ds$. For a deterministic target, $v_{\check\pi_\theta}(s) = q_{\check\pi_\theta}(s,\check\pi_\theta(s))$, so

$$
\nabla_\theta V_b(\check\pi_\theta) = \int\mu_b(s)\nabla_\theta q_{\check\pi_\theta}(s,\check\pi_\theta(s))\,ds = \int\mu_b(s)\,\nabla_\theta\check\pi_\theta(s)\,\nabla_aq_{\check\pi_\theta}(s,a)\big|_{a=\check\pi_\theta(s)}\,ds
$$

(with $\mu_b$ the discounted state distribution under $b$, we recover the DPG theorem) $\Rightarrow$ **no importance sampling** on actions, and with a SARSA (TD) critic, no IS at all.
- behavior: $A_{t+1} = \check\pi_{\theta_k}(S_{t+1}) + \mathcal{N}(0,\sigma^2I)$ (stochastic exploration around the deterministic policy)
- critic: $\delta_t = R_{t+1}+\gamma q_{\psi_k}(S_{t+1},A_{t+1}) - q_{\psi_k}(S_t,A_t)$,  $\psi_{k+1} = \psi_k + \alpha_q\,\delta_t\,\nabla_\psi q_{\psi_k}(S_t,A_t)$
- actor: $\theta_{k+1} = \theta_k + \alpha_k\,\nabla_\theta\check\pi_{\theta_k}(S_t)\,\nabla_aq_{\psi_k}(S_t,a)\big|_{a=\check\pi_{\theta_k}(S_t)}$

(basis of DDPG / TD3 in deep RL).
