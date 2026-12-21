# Lesson 3 — Policy gradient for continuing tasks, baselines, policy evaluation

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, §5.3), converted to markdown (worked examples, long proofs and figures left out).

## Policy gradient for continuing tasks and finite spaces

**Goal:** extend the episodic PG $\nabla_\theta V(\pi_\theta) = \mathbb{E}_\tau\big[\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t)G_t\big]$ to continuing tasks: $v_{\pi_\theta}(s) = \mathbb{E}_{\pi_\theta}\big[\sum_{t\ge0}\gamma^t R_{t+1}\mid S_0=s\big]$, $\gamma<1$.  
We start with **finite** state and action spaces: $|\mathcal{S}|<\infty$, $|\mathcal{A}|<\infty$.

**Product rule:** $v_{\pi_\theta}(s) = \mathbb{E}_{\pi_\theta}[q_{\pi_\theta}(s,a)] = \sum_{a\in\mathcal{A}}\pi_\theta(a\mid s)\,q_{\pi_\theta}(s,a)$, so the gradient w.r.t. $\theta$ becomes

$$
\nabla_\theta v_{\pi_\theta}(s) = \sum_{a\in\mathcal{A}} q_{\pi_\theta}(s,a)\,\nabla_\theta\pi_\theta(a\mid s) + \sum_{a\in\mathcal{A}}\pi_\theta(a\mid s)\,\nabla_\theta q_{\pi_\theta}(s,a)
$$

**Recursion between $q$ and $v$ (Bellman equation II):**

$$
q_{\pi_\theta}(s,a) = \mathbb{E}_{(R_1, S_1)}\big[R_1 + \gamma v_{\pi_\theta}(S_1)\mid S_0=s,A_0=a\big] = \mathbb{E}[R_1\mid S_0=s,A_0=a] + \gamma\sum_{s'\in\mathcal{S}}p(s'\mid s,a)\,v_{\pi_\theta}(s')
$$

Since $\nabla_\theta\mathbb{E}[R_1\mid S_0=s,A_0=a] = 0$ (the reward does not depend on $\theta$), the gradient of the Q-function is

$$
\nabla_\theta q_{\pi_\theta}(s,a) = \gamma\sum_{s'\in\mathcal{S}}p(s'\mid s,a)\,\nabla_\theta v_{\pi_\theta}(s')
$$

**$\Rightarrow$ System of linear equations** in $\nabla_\theta v_{\pi_\theta}(s)$:

$$
\boxed{x = y + \gamma Bx} \quad\text{with}\quad x(s) = \nabla_\theta v_{\pi_\theta}(s),\quad y(s) = \sum_{a}q_{\pi_\theta}(s,a)\nabla_\theta\pi_\theta(a\mid s),\quad B(s,s') = \sum_{a}\pi_\theta(a\mid s)\,p(s'\mid s,a)
$$

**Solving:** $x = (I-\gamma B)^{-1}y = \Big(\sum_{t=0}^{\infty}\gamma^t B^t\Big)y$ (geometric / Neumann series)

**Thm (Chapman-Kolmogorov):** the $t$-step transition matrix is the $t$-th power of $B$: $\mathbf{B}_t = B^t$  
**Discounted state distribution:** $\rho_\theta(s_i,s_j) = (1-\gamma)\sum_{t\ge0}\gamma^t P(S_0=s_i\to S_t=s_j)$  
$\Rightarrow$ (discounted) probability under $\pi_\theta$ of reaching $s_j$ from $s_i$, $(1-\gamma)$ = normalization factor

**Thm (Policy gradient, finite MDP):** for continuing tasks ($\gamma<1$),

$$
\boxed{\nabla_\theta v_{\pi_\theta}(s_i) = (1-\gamma)^{-1}\,\mathbb{E}_{S\sim\rho_\theta(s_i),\,A\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(A\mid S)\,q_{\pi_\theta}(S,A)\big]}
$$

**Corollary:** $\nabla_\theta V(\pi_\theta) = (1-\gamma)^{-1}\,\mathbb{E}_{s_0\sim\mu_0,\,S\sim\rho_\theta(s_0),\,A\sim\pi_\theta(S)}\big[\nabla_\theta\log\pi_\theta(A\mid S)\,q_{\pi_\theta}(S,A)\big]$  
$\Rightarrow$ we need to sample from $\rho_\theta$ (see below), and the same result holds for continuous spaces

## Policy gradient for continuing tasks and infinite spaces

Same derivation with integrals instead of sums (product rule + Bellman II) $\Rightarrow$ **system of linear integral equations:**

$$
x(s) = y(s) + \gamma\int_\mathcal{S}B(s,s')\,x(s')\,ds', \qquad y(s) = \int_\mathcal{A}q_{\pi_\theta}(s,a)\nabla_\theta\pi_\theta(a\mid s)\,da, \quad B(s,s') = \int_\mathcal{A}\pi_\theta(a\mid s)p(s'\mid s,a)\,da
$$

This is a **Fredholm integral equation of the second kind** ($x(s) = y(s) + \gamma\int_\mathcal{S}B(s,s')\,x(s')\,ds'$ for $x$)

**Prop:** if $B$ and $y$ are continuous and $\sup_{s}\gamma\int_\mathcal{S}|B(s,s')|ds' < 1$, there exists a unique continuous solution $x$, given by the **Liouville-Neumann series**

$$
x(s) = \sum_{t\ge0}\gamma^t\varphi_t(s), \qquad \varphi_0 = y, \quad \varphi_t(s) = \int_{\mathcal{S}^t}B(s,s_1)\cdots B(s_{t-1},s_t)\,y(s_t)\,ds_1\dots ds_t
$$

Hence $\nabla_\theta v_{\pi_\theta}(s) = \int_\mathcal{S}\sum_{t\ge0}\gamma^t P(S_0=s\to S_t=s')\int_\mathcal{A}q_{\pi_\theta}(s',a)\nabla_\theta\pi_\theta(a\mid s')\,da\,ds'$: we find again $\rho_\theta(s,s') = (1-\gamma)\sum_t\gamma^tP(S_0=s\to S_t=s')$, and with the log trick

$$
\nabla_\theta v_{\pi_\theta}(s) = (1-\gamma)^{-1}\,\mathbb{E}_{S\sim\rho_\theta(s),A\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(A\mid S)\,q_{\pi_\theta}(S,A)\big] \quad\Rightarrow\text{ same result as for finite MDPs !}
$$

$\Rightarrow$ two problems: $q_{\pi_\theta}$ is unknown, and how do we sample from $\rho_\theta$ ?

**Equivalence between finite and infinite horizon** (the "geometric horizon" trick)  
  
More generally, take a **random horizon $T\sim\mathrm{Geom}(1-\gamma)$, independent of the MDP**:

$$
v_\pi(s) = \mathbb{E}_{T,\pi}\Big[\sum_{t=0}^{T}R_{t+1}\Big|S_0=s\Big] = \sum_{t\ge0}\mathbb{E}\big[\mathbf{1}_{(t\le T)}\big]\,\mathbb{E}_\pi[R_{t+1}\mid S_0=s] = \sum_{t\ge0}\gamma^t\,\mathbb{E}_\pi[R_{t+1}\mid S_0=s]
$$

$\Rightarrow$ **a discounted continuing task = an undiscounted episodic task with geometric horizon**. Same for $q_\pi$.

**Stochastic approximation of $q_{\pi_\theta}(s,a)$:** draw $T\sim\mathrm{Geom}(1-\gamma)$, generate a trajectory of $T+1$ steps starting with action $a$ in state $s$ then following $\pi_\theta$, and set $\hat q_{\pi_\theta} = \sum_{t=0}^{T}R_{t+1}$ ($T+1$ rewards, since $\mathbb{P}(T=t)=\gamma^t(1-\gamma)$ starts at $t=0$) $\Rightarrow$ **unbiased**: $\mathbb{E}[\hat q_{\pi_\theta}] = q_{\pi_\theta}(s,a)$.

**Sampling from $\rho_\theta(s,\cdot)$:** same geometric horizon trick. With $T\sim\mathrm{Geom}(1-\gamma)$ independent of the MDP and $\mathbb{P}(T=t) = \gamma^t(1-\gamma)$:

$$
\mathbb{P}(S_T = s'\mid S_0=s) = \sum_{t\ge0}\mathbb{P}(S_t=s'\mid S_0=s)\,\mathbb{P}(T=t) = (1-\gamma)\sum_{t\ge0}\gamma^t\,\mathbb{P}(S_t=s'\mid S_0=s) = \rho_\theta(s,s')
$$

$\Rightarrow$ run $\pi_\theta$ for a geometric number of steps: the state where you stop is a sample of $\rho_\theta$

**PG algorithm for continuing tasks**
- for $k=0,1,\dots$: draw $S_0\sim\mu$ and $T\sim\mathrm{Geom}(1-\gamma)$, run $A_t\sim\pi_{\theta_k}(\cdot\mid S_t)$ for $t<T$ (sample $S_T\sim\rho_\theta$)
- draw $T_Q\sim\mathrm{Geom}(1-\gamma)$, continue for $t = T,\dots,T+T_Q$ and set $\hat q_{\pi_\theta} = \sum_{t=T}^{T+T_Q} R_{t+1}$ (estimate of $q_{\pi_\theta}(S_T,A_T)$)
- $\theta_{k+1} = \theta_k + \alpha_k\,\nabla_\theta\log\pi_{\theta_k}(A_T\mid S_T)\,\hat q_{\pi_\theta}$ (stochastic gradient step)

## Baselines

**Baseline:** use $\nabla_\theta\log\pi_\theta(A_t\mid S_t)\,\big(G_t - b(S_t)\big)$. It stays **unbiased** for any $b$ depending only on the state:

$$
\mathbb{E}_{\pi_\theta}[\nabla_\theta\log\pi_\theta(A_t\mid S_t)b(S_t)] = \int_\mathcal{S}b(s)\rho(s)\underbrace{\int_\mathcal{A}\nabla_\theta\log\pi_\theta(a\mid s)\pi_\theta(a\mid s)\,da}_{=\nabla_\theta\int_\mathcal{A}\pi_\theta(a\mid s)da\ =\ \nabla_\theta1\ =\ 0}ds = 0
$$

**Choosing $b$:** the mean is unchanged, so reducing the variance = reducing the second moment

$$
\mathbb{E}\big[\|\nabla_\theta\log\pi_\theta\|^2(G_t-b(S_t))^2\big] = \underbrace{\mathbb{E}\big[\|\nabla_\theta\log\pi_\theta\|^2G_t^2\big]}_{\text{REINFORCE}} + \mathbb{E}\big[\|\nabla_\theta\log\pi_\theta\|^2b(S_t)^2\big] - 2\,\mathbb{E}\big[\|\nabla_\theta\log\pi_\theta\|^2G_tb(S_t)\big]
$$

$\Rightarrow$ need $\mathbb{E}[\|\nabla_\theta\log\pi_\theta\|^2b(S_t)^2] \le 2\,\mathbb{E}[\|\nabla_\theta\log\pi_\theta\|^2G_tb(S_t)]$, i.e. maximize the last term, which is a covariance (since $\mathbb{E}[\nabla_\theta\log\pi_\theta\,b(S_t)] = 0$) $\Rightarrow$ $b(S_t)$ must be strongly correlated with $G_t$:

$$
\mathrm{cov}(b(S_t),G_t) = \mathbb{E}_{S_t}\big[b(S_t)\,\mathbb{E}_\pi[G_t\mid S_t]\big] - \mathbb{E}[b(S_t)]\,\mathbb{E}_{S_t}\big[\mathbb{E}_\pi[G_t\mid S_t]\big] = \mathrm{cov}\big(b(S_t),v_\pi(S_t)\big)
$$

$\Rightarrow$ maximized for $\boxed{b(s) = v_\pi(s)}$: $\theta_{k+1} = \theta_k + \alpha_k\sum_{t=0}^{T-1}\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)\big(G_t - v_\pi(S_t)\big)$  
$\Rightarrow$ to improve PG, we need to **estimate the value function**.

## Estimating the value function

**Monte Carlo methods** (tabular, finite $\mathcal{S}$)
- **First-visit MC:** generate an episode with $\mu_0,\pi$, going backward $t = T-1,\dots,0$, compute $G \leftarrow \gamma G + R_{t+1}$, if $S_t$ is visited for the first time in the episode: $n(S_t)\mathrel{+}=1$, $v(S_t) \leftarrow v(S_t)\frac{n(S_t)-1}{n(S_t)} + \frac{G}{n(S_t)}$ (running mean)  
  $\Rightarrow$ returns are i.i.d. $\Rightarrow$ LLN guarantees (bounded variance + Chebyshev give rates).  
- **Constant-step MC:** fit $\hat v_s$ by SGD on $J(\hat v_s) = \frac12\|\hat v_s - v_\pi(s)\|^2$, whose gradient is $\hat v_s - \mathbb{E}_\pi[G_t\mid S_t=s]$: $\hat v(S_t) \leftarrow \hat v(S_t) - \alpha(\hat v(S_t) - G_t) = (1-\alpha)\hat v(S_t) + \alpha G_t$ $\Rightarrow$ recursive averaging.

**Temporal difference (TD) methods: Bellman equation + stochastic approximation**
- The Bellman operator $\mathcal{B}(v)(s) = \mathbb{E}_\pi[R_{t+1}+\gamma v(S_{t+1})\mid S_t=s]$ is a $\gamma$-contraction: $\max_s|\mathcal{B}(v)-\mathcal{B}(v')|\le\gamma\max_s|v-v'|$, so $\|\mathcal{B}^k(v)-\mathcal{B}^k(v')\|_\infty\le\gamma^k\|v-v'\|_\infty$ and $v_\pi$ is the only fixed point.
- Find the root of $F(v)(s) = \mathbb{E}_\pi[R_{t+1}+\gamma v(S_{t+1}) - v(S_t)\mid S_t=s]$ with Robbins-Monro ($\theta_{k+1} = \theta_k + \alpha_kf(\theta_k,\xi_k)$):

  $$
  v_{k+1}(S_t) = v_k(S_t) + \alpha\big(R_{t+1} + \gamma v_k(S_{t+1}) - v_k(S_t)\big) = (1-\alpha)v_k(S_t) + \alpha\big(R_{t+1}+\gamma v_k(S_{t+1})\big)
  $$

  $\Rightarrow$ **TD(0)**: recursive averaging and/or **bootstrapping** (the target uses the current estimate).

**Tabular TD(0):** for each episode, $S_0\sim\mu_0$, at each step take $A\sim\pi(\cdot\mid S_t)$, observe $R_{t+1},S_{t+1}$, update $\hat v(S_t)\leftarrow\hat v(S_t)+\alpha\big(R_{t+1}+\gamma\hat v(S_{t+1})-\hat v(S_t)\big)$.
- **TD error** $\delta_t \triangleq R_{t+1}+\gamma v(S_{t+1})-v(S_t)$: stochastic approximation of the Bellman equation, appears in many RL algorithms

**TD($\lambda$) = bridging the gap between MC and TD(0)** (MC: one update per episode $\leftrightarrow$ TD: one update per step)
- **$n$-step bootstrapping:** $v_{k+1}(S_t) = v_k(S_t) + \alpha\big(G_{t:t+n-1} + \gamma^nv_k(S_{t+n}) - v_k(S_t)\big)$, with $G_{t:t+n-1} = R_{t+1}+\gamma R_{t+2}+\dots+\gamma^{n-1}R_{t+n}$  
  ($n=1$: TD(0), $n\to\infty$: MC)
- **TD($\lambda$) = $\lambda$-returns + eligibility traces:** geometric average of all $n$-step targets, $G_t^\lambda = (1-\lambda)\sum_{n=1}^{T-t-1}\lambda^{n-1}G_t^{(n)} + \lambda^{T-t-1}G_t$, where $G_t^{(n)} = G_{t:t+n-1}+\gamma^nv(S_{t+n})$ is the $n$-step target, and update $v(S_t)\leftarrow v(S_t) + \alpha\big(G_t^\lambda - v(S_t)\big)$  
  ($\lambda=0$: TD(0), $\lambda=1$: MC)

**Function approximation for the value function** Tabular methods only work for (small) discrete state spaces $\Rightarrow$ parametrize $\hat v_\psi(s)\approx v_\pi(s)$, $\hat v_\psi:\mathcal{S}\to\mathbb{R}$ (linear, NN...), $\psi\in\mathbb{R}^p$ (different from the $\theta$ of $\pi_\theta$), input = features $x(s)$. Minimize the **mean-square error**:

$$
\min_\psi\ \bar J(\psi) \triangleq \tfrac12\,\mathbb{E}_{s\sim\nu}\big[(v_\pi(s)-\hat v_\psi(s))^2\big] \quad\text{by SGD:}\quad \psi_{k+1} = \psi_k + \alpha\big(v_\pi(s_t) - \hat v_{\psi_k}(s_t)\big)\nabla_\psi\hat v_{\psi_k}(s_t)
$$

**Replacing the unknown target $v_\pi(S_t)$:**
- **MC with FA:** unbiased target $G_t = \sum_{t'\ge t}\gamma^{t'-t}R_{t'+1}$: $\psi \leftarrow \psi + \alpha\big(G_t - \hat v_\psi(S_t)\big)\nabla_\psi\hat v_\psi(S_t)$ (backward pass over each episode, as before)
- **TD(0) with FA:** bootstrapped target $R_{t+1}+\gamma\hat v_\psi(S_{t+1})$: $\psi \leftarrow \psi + \alpha\big(R_{t+1}+\gamma\hat v_\psi(S_{t+1}) - \hat v_\psi(S_t)\big)\nabla_\psi\hat v_\psi(S_t)$ (at every step)  
  $\Rightarrow$ **semi-gradient method**: not the gradient of $(R_{t+1}+\gamma\hat v_\psi(S_{t+1})-\hat v_\psi(S_t))^2$ (the gradient w.r.t. $\hat v_\psi(S_{t+1})$ is missing). Less robust than true gradient methods (reliable only when $\hat v_{\psi_{k+1}}\approx\hat v_{\psi_k}$), but they work well in practice and are often much faster.
- **TD($\lambda$), backward view (eligibility traces):** $\delta_t = R_{t+1}+\gamma\hat v_\psi(S_{t+1})-\hat v_\psi(S_t)$,  $e_t = \gamma\lambda e_{t-1} + \nabla_\psi\hat v_\psi(S_t)$,  $\psi\leftarrow\psi+\alpha\,\delta_t\,e_t$
