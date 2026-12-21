# Course recap — all of RL in 11 slides (+ synthesis)

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, last subsection), the last two parts are a synthesis made by me and not present in the original lesson slides.

## The problem: MDP, value functions, policies

**MDP:** a tuple $(\mathcal{S},\mathcal{A},\mathcal{R},p)$, with $p$ a **Markov** transition probability: for all $\mathcal{S}'\subseteq\mathcal{S}$, $\mathcal{R}'\subseteq\mathcal{R}$,

$$
\mathbb{P}[S_{t+1}\in\mathcal{S}',R_{t+1}\in\mathcal{R}'\mid S_t,A_t,\dots,S_0,A_0] = \mathbb{P}[S_{t+1}\in\mathcal{S}',R_{t+1}\in\mathcal{R}'\mid S_t=s,A_t=a] = p(\mathcal{S}',\mathcal{R}'\mid s,a)
$$

Actions from a **parametrized policy**, deterministic $a = \pi_\theta(s)$ ($\mathcal{S}\to\mathcal{A}$) or stochastic $a\sim\pi_\theta(a\mid s)$ ($\mathcal{A}\times\mathcal{S}\to\mathbb{R}_+$). **Goal:** best policy in $\mathcal{P} = \{\pi_\theta\mid\theta\in\Theta\subseteq\mathbb{R}^d\}$,

$$
\boxed{
\max_{\theta\in\Theta}\ V(\pi_\theta) = \mathbb{E}_{s\sim\mu}[v_{\pi_\theta}(s)] = \int\mu(s)\,\mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{\infty}\gamma^tR_{t+1}\,\Big|\,S_0=s\Big]ds
}
$$

($\mu$: a fixed initial state distribution, or one that depends on $\pi$, e.g. the associated stationary measure).

**Value functions:** expected return (ER) of following $\pi$

$$
v_\pi(s) = \mathbb{E}_\pi[G_t\mid S_t=s] = \mathbb{E}_\pi\Big[\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}\,\Big|\,S_t=s\Big]
$$

$$
q_\pi(s,a) = \mathbb{E}_\pi[G_t\mid S_t=s,A_t=a] = \mathbb{E}_\pi\Big[\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}\,\Big|\,S_t=s,A_t=a\Big]
$$

$\Rightarrow$ $v_\pi(s)$: what **being in** $s$ is worth under $\pi$,  $q_\pi(s,a)$: what **doing** $a$ in $s$ is worth under $\pi$.

**Why bother ?** (greedy policies)
- with $q_\star(s,a) = \max_\pi q_\pi(s,a)$: best action $\pi^\star(s) = \arg\max_aq_\star(s,a)$; with only $q_\pi$, $\pi'(s) = \arg\max_aq_\pi(s,a)$ is already better
- with $v_\star(s) = \max_\pi v_\pi(s)$: $\pi^\star(s) = \arg\max_a\mathbb{E}_{R_{t+1},S_{t+1}}[R_{t+1}+\gamma v_\star(S_{t+1})\mid S_t=s,A_t=a] = \arg\max_a r(s,a)+\gamma\sum_{s'}p(s'\mid a,s)v_\star(s')$ (**needs the model** $p$); with only $v_\pi$, $\pi'(s) = \arg\max_a r(s,a)+\gamma\sum_{s'}p(s'\mid a,s)v_\pi(s')$ is better

## Maximizing the value function: policy gradient

The expectation is over all trajectories under $\pi_\theta(a\mid s)$: $v_{\pi_\theta}(s) = \sum_{k=0}^{\infty}\int_{H_k}\gamma^kr_{k+1}\prod_{j=0}^{k-1}p(s_{j+1},r_{j+1}\mid s_j,a_j)\,\pi_\theta(a_j\mid s_j)\,dH_k$ $\Rightarrow$ **stochastic gradient ascent** $\theta_{k+1} = \theta_k+\alpha_k\nabla_\theta V(\pi_\theta)$, $\alpha_k>0$. How do we compute $\nabla_\theta V(\pi_\theta)$ ?

**Thm (episodic tasks,** $T<\infty$, $\gamma = 1$**):** with $\mathbb{E}_\tau$ w.r.t. the distribution of trajectories induced by $\pi_\theta$ and $\mu$,

$$
\boxed{
\nabla_\theta V(\pi_\theta) = \mathbb{E}_\tau\Big[\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t)\,G_t\Big]
}
$$

**Thm (continuing tasks,** $\gamma<1$**):** with the discounted state distribution $\rho_\theta(s,s') = (1-\gamma)\sum_{t=0}^{\infty}\gamma^tP(S_0=s\to S_t=s')$,

$$
\boxed{
\nabla_\theta V(\pi_\theta) = (1-\gamma)^{-1}\,\mathbb{E}_{s_0\sim\mu,\,S\sim\rho_\theta(s_0),\,A\sim\pi_\theta(S)}\big[\nabla_\theta\log\pi_\theta(A\mid S)\,q_{\pi_\theta}(S,A)\big]
}
$$

It involves an **expectation** $\Rightarrow$ reduce the variance with **baselines**, restrict policy updates with **trust region methods**  
It involves the **Q-function** $\Rightarrow$ better estimates of $q$ with **actor-critic methods**, or estimate and use $q$ directly (**Q-learning**)

## Baselines and actor-critic methods

**Baselines:** reduce the variance by modifying the gradient,

$$
\theta_{k+1} = \theta_k+\alpha_k\sum_{t=0}^{T-1}\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)\big(G_t-v_\pi(S_t)\big), \qquad \text{unbiased since } \mathbb{E}[\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)\,b(S_t)] = 0 \text{ for any } b(s)
$$

**Estimating the state value function:**
- Monte Carlo: $v(S_t) = (1-\alpha)v(S_t)+\alpha G_t$
- temporal difference: $v(S_t) = v(S_t)+\alpha\big[R_{t+1}+\gamma v(S_{t+1})-v(S_t)\big]$
- function approximation: $\psi = \psi+\alpha\big(G_t-\hat v_\psi(S_t)\big)\nabla_\psi\hat v_\psi(S_t)$  or  $\psi = \psi+\alpha\big(R_{t+1}+\gamma\hat v_\psi(S_{t+1})-\hat v_\psi(S_t)\big)\nabla_\psi\hat v_\psi(S_t)$

**Actor-critic methods:** reduce the variance by improving the estimate of $q_{\pi_\theta}(S,A)$ in the gradient. **Estimating the action value function:**
- Monte Carlo: $q(S_t,A_t) = (1-\alpha)q(S_t,A_t)+\alpha G_t$
- temporal difference (SARSA): $q(S_t,A_t) = q(S_t,A_t)+\alpha_k\big(R_{t+1}+\gamma q(S_{t+1},A_{t+1})-q(S_t,A_t)\big)$
- AC + baseline = **advantage**: $a_\pi(s,a) = q_\pi(s,a)-v_\pi(s)$
- **off-policy**: train a **target** policy using a different **behavior** policy (importance sampling)

## Modern policy gradient methods

**From parameter space to policy space:**

$$
\boxed{
\theta_{k+1}\in\arg\max_\theta\ L_{\pi_{\theta_k}}(\pi_\theta) \triangleq \mathbb{E}_{\pi_{\theta_k}}\Big[\sum_{t=0}^{\infty}\gamma^t\frac{\pi_\theta(A_t\mid S_t)}{\pi_{\theta_k}(A_t\mid S_t)}\,a_{\pi_{\theta_k}}(S_t,A_t)\Big] \quad\text{s.t.}\quad \mathbb{E}_{S\sim d_\pi}\big[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid S)\,\|\,\pi_{\theta_k}(\cdot\mid S))\big]\le\delta
}
$$
- **NPG** = a trust region method for policy gradient: $\theta_{k+1} = \theta_k+\alpha_kH_{\theta_k}^{-1}g_{\theta_k}$, with $g_{\theta_k} = \nabla_\theta L_{\pi_{\theta_k}}(\pi_\theta)\big|_{\theta=\theta_k}$ and $H_{\theta_k} = \mathbb{E}_{\pi_{\theta_k}}\big[\nabla_\theta\log\pi_{\theta_k}(A\mid S)\nabla_\theta\log\pi_{\theta_k}(A\mid S)^\top\big]$
- **TRPO** = conjugate gradient for $H_{\theta_k}^{-1}g_{\theta_k}$ + line search for $\alpha_k$
- **PPO** = "hacking" TRPO with penalty methods and gradient clipping

## Constrained RL

**Looking at a different problem:**

$$
\max_{\pi\in\mathcal{P}(\mathcal{S})}\ V_0(\pi) \triangleq \mathbb{E}_\pi\Big[\frac1T\sum_{t=0}^{T-1}\gamma^tr_0(s_t,a_t)\Big] \quad\text{s.t.}\quad V_1(\pi) \triangleq \mathbb{E}_\pi\Big[\frac1T\sum_{t=0}^{T-1}\gamma^tr_1(s_t,a_t)\Big]\ge c_1
$$

**Primal-dual methods and state augmentation:**

$$
\theta_{k+1} = \theta_k+\eta\Big[\frac1T\sum_{t=0}^{T-1}\gamma^t\big(r_0(s_t,a_t)+\lambda_kr_1(s_t,a_t)\big)\Big]\nabla_\theta\log\pi_\theta(a_0\mid s_0), \qquad \lambda_{k+1} = \Big[\lambda_k-\eta\Big(\frac1T\sum_{t=0}^{T-1}\gamma^tr_1(s_t,a_t)-c_1\Big)\Big]_+
$$

## One formula to rule them all

Almost every algorithm of the course is $\hat\nabla_\theta V(\pi_\theta) = \sum_t\Psi_t\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)$, with a different weight $\Psi_t$ ("how good was this action ?"):

<div class="center">

| Method (lesson) | Weight $\Psi_t$ | Bias | Comment |
|:---|:---|:---|:---|
| REINFORCE (2) | $G_t$ | none | high variance, end of episode needed |
| \+ baseline (3) | $G_t-v(S_t)$ | none for any $b(S_t)$ | $\mathbb{E}[\nabla_\theta\log\pi_\theta\,b(S_t)] = 0$ |
| MC / SARSA actor-critic (4) | $q(S_t,A_t)$ | none if $q=q_\pi$ | less variance (Rao-Blackwell) |
| A2C (4) | $\delta_t = R_{t+1}+\gamma v(S_{t+1})-v(S_t)$ | none if $v=v_\pi$ | step by step |
| GAE (5) | $\sum_l(\gamma\lambda)^l\delta_{t+l}$ | tuned by $\lambda$ | $\lambda=0$: A2C, $\lambda=1$: $G_t-v(S_t)$ |
| off-policy AC (4) | $\frac{\pi_\theta(A_t\mid S_t)}{b(A_t\mid S_t)}\,\delta_t$ | drops the $\nabla_\theta q$ term | data from a behavior policy $b$ |
| RLOO (5) | $r_i-\frac{1}{G-1}\sum_{j\ne i}r_j$ | none | no critic, $G$ answers per prompt |
| GRPO (5) | $\frac{r_i-\text{mean}}{\text{std}}$ + clipped ratio | yes (std, $1/|y_i|$) | no critic |
| PPO (5, 6) | $a_{\pi_k}$ + clipped ratio | yes (clipping) | several updates per batch |

</div>

Exceptions: **DPG** (no expectation over actions, $\nabla_\theta\check\pi_\theta\nabla_aq$), **Q-learning** (learn $q^\star$, no explicit policy), **DPO** (supervised loss on pairs).

## LLM post-training (really quick recap)

LLM = softmax policy, prompt = state, token (or answer) = action, deterministic transitions, reward at the end. $\max_\pi\mathbb{E}[r]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$ has solution $\pi^\star\propto\pi_{\text{ref}}\,e^{r/\beta}$, then two routes:
- **online RL** (RLOO, PPO, GRPO): sample from $\pi_\theta$, policy gradient with $R_\beta = r-\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$
- **offline** (DPO): invert $\pi^\star$ to write $r$ as a function of the policy, plug it into Bradley-Terry, $Z(x)$ cancels $\Rightarrow$ logistic loss on preference pairs
