# Lesson 1 — RL, MDPs, value functions, planning

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, §5.1), converted to markdown (worked examples, long proofs and figures left out).

## Intro RL

**Def (RL):** model-free framework for sequential decision making
- no prior knowledge of the environment, only feedback from the environment in the form of rewards $\rightarrow$ trial and error
- current actions influence the future $\rightarrow$ non-iid setting

At each $t = 0,1,\dots$: the agent observes $s_t \in \mathcal{S}$, picks $a_t \in \mathcal{A}$ according to $\pi_t$, the environment returns $r_{t+1} \in \mathbb{R}$ and $s_{t+1}$. **Goal:** select actions that maximize $\sum_t r_t$ (not just $r_t$).

**Agent:** the entity that interacts with the environment, takes actions and receives rewards
- **State:** captures "sufficient information" to determine what happens next (based on our actions) – e.g. board position, screen image / sentence fragment (LLMs), stock values.
- **Reward** $r_t$: scalar feedback signal (e.g. win/lose, score, human preference (LLMs), money) after taking an action $a_t$ in state $s_t$ and transitioning to state $s_{t+1}$
  - only feedback the agent receives (model-free: no explicit teacher)
  - should be defined only in terms of the goal: *what* we want to accomplish, not *how* (otherwise: reward shaping)

**Policy:** determines the agent behavior (its actions)
- Deterministic: $a_t = \pi_t(s_t, H_t)$
- Stochastic: $a_t \sim \pi_t(s_t, H_t)$, i.e. $\pi_t(a \mid s_t, H_t) = \mathbb{P}(A_t = a \mid S_t = s_t, H_t)$

**History / trajectory:** all observables up to $t$: $H_t = \{S_0, A_0, R_1, S_1, A_1, R_2, \dots, S_{t-1}, A_{t-1}, R_t\}$

**Properties of RL** (vs other ML paradigms):
- Time really matters (sequential, non-iid data)
- Weak supervision: we don't know the right answer, only how good our current answer is (reward)
- Trial and error: the agent must discover a good policy from experience
  - **Exploration:** find more information about the environment
  - **Exploitation:** use known information to maximize reward

## MC and MDP

**Markov Decision Process:**  
**Def (MDP):** a set of states $\mathcal{S}$, a set of actions $\mathcal{A}$ (finite or countable), rewards $\mathcal{R}\subseteq\mathbb{R}$, and a **controlled Markov transition:**

$$
\mathbb{P}[S_{t+1}=s, R_{t+1}=r \mid S_t, A_t, S_{0:t-1}, A_{0:t-1}] = \mathbb{P}[S_{t+1}=s, R_{t+1}=r \mid S_t, A_t]
$$

$\Rightarrow$ memoryless: only depends on current state and action.

**Def (Markovian policy):** $\pi_t(a \mid s) = \mathbb{P}[A_t = a \mid S_t = s]$ (does not depend on the whole history).

**Fact: MDP + Markovian policy = Markov chain:** Trajectory ($T$ = horizon):

$$
\begin{aligned}
H_T &= S_{0:T-1}, A_{0:T-1}, R_{1:T-1}, R_T, S_T \\
\mathbb{P}[H_T] &= \mathbb{P}[S_T, R_T, A_{T-1} \mid H_{T-1}] \mathbb{P}[H_{T-1}] \\
&= \mathbb{P}[S_T, R_T \mid A_{T-1}, S_{T-1}] \mathbb{P}[A_{T-1} \mid S_{T-1}] \mathbb{P}[H_{T-1}] \\
&= \mathbb{P}[S_T, R_T \mid A_{T-1}, S_{T-1}] \pi_{T-1}[A_{T-1} \mid S_{T-1}] \mathbb{P}[H_{T-1}] \\
&= \Big(\prod_{t=0}^{T-1} \mathbb{P}[S_{t+1}, R_{t+1} \mid A_t, S_t]\;\pi_t(A_t \mid S_t)\Big)\,\mathbb{P}[S_0]
\end{aligned}
$$

(proof: condition on $H_{T-1}$ then $A_{T-1}$, use Markov property + Markovian policy, recurse)

**Thm (Markovian policies are enough):** for any $\tilde\pi_t(\cdot\mid S_{0:t})$ and $\mu_0$, $\exists$ Markovian $\pi_t(\cdot\mid S_t)$ s.t. $\mathbb{P}_{\tilde\pi}(H_t) = \mathbb{P}_\pi(H_t)\ \forall t$. $\Rightarrow$ no need for non-Markovian policies if the goal only depends on trajectory probabilities (occupancy measures). For continuing tasks ($T\to\infty$), the optimum is reached by a **stationary** policy.

**Transition and reward functions**
- Transition: $p(s'\mid s,a) = \mathbb{P}[S_{t+1}=s' \mid S_t=s, A_t=a] = \sum_{r} p(s',r\mid s,a)$
- Reward state $s$ to $s'$ by action $a$: $r(s,a,s') = \mathbb{E}[R_{t+1}\mid S_t = s, A_t = a, S_{t+1} = s'] = \sum_r r\,\frac{p(s',r\mid s,a)}{p(s'\mid s,a)}$
- Reward for taking action $a$ in state $s$: $r(s,a) = \mathbb{E}[R_{t+1}\mid S_t = s, A_t = a] = \sum_r r \sum_{s'} p(s',r\mid s,a)$
- $r(s)$: reward for reaching $s$

## Returns and episodes

**Return:** $G_t = R_{t+1} + R_{t+2} + \dots + R_T$
- **Episodic task:** finite horizon $T$ (can be random), e.g. tic-tac-toe
- **Continuing task:** $T=\infty$, discount $\gamma\in(0,1)$: $G_t = \sum_{k\ge0}\gamma^k R_{t+k+1}$ ($\gamma$ = relative importance of the future)

**Why discount ?** mathematical convenience: $|R_t|<B \Rightarrow |G_0| \le \sum_{k=0}^{\infty} \gamma^k |R_{t+k+1}| \le \frac{B}{1-\gamma}$. If all episodes terminate, $\gamma=1$ is OK.

**Unified form:** absorbing terminal state with zero reward $\Rightarrow G_t = \sum_{k=t+1}^{T}\gamma^{k-t-1}R_k$ with $T=\infty$ or $\gamma=1$ (not both)

**Expected return:** $\mathbb{E}_\pi[G_t] = \sum_k \gamma^k\,\mathbb{E}_{\pi}[R_{t+k+1}] \quad \rightarrow \quad$ **Goal:** find $\pi$ maximizing $\mathbb{E}_\pi[G_t]$

## Value functions

**State value function:** the expected return of the policy $\pi$ starting from state $s$ at time $t$:

$$
v_{\pi,t}(s) = \mathbb{E}_\pi[G_t \mid S_t = s] = \mathbb{E}_\pi[\sum_{k=t+1}^{T}\gamma^{k-t-1}R_k \mid S_t = s] \quad \text{ for all } s \in \mathcal{S}, t \in [0, T]
$$

"what being in $s$ at $t$ is worth under $\pi$"

**Action value function (Q):** the expected return of the policy $\pi$ starting from state $s$, taking action $a$ at time $t$:

$$
q_{\pi,t}(s,a) = \mathbb{E}_\pi[G_t \mid S_t=s, A_t=a] \quad \text{ for all } s \in \mathcal{S}, a \in \mathcal{A}, t \in [0, T]
$$

"what doing $a$ in $s$ at $t$ is worth under $\pi$"

**Link:** $v_{\pi,t}(s) = \sum_a \pi_t(a\mid s)\,q_{\pi,t}(s,a) = \mathbb{E}_{a\sim\pi_t}[q_{\pi,t}(s,a)]$

**Goal:** $\pi^\star \in \arg\max_\pi V(\pi) \triangleq \mathbb{E}_{s\sim\mu_0}[v_{\pi,0}(s)]$

**Why bother ?** (greedy policies)
- With $q_t^\star(s,a) = \max_\pi q_{\pi,t}(s,a)$: $\pi_t^\star(s) = \arg\max_a q_t^\star(s,a)$ with only $q_\pi$, $\pi'_t(s)=\arg\max_a q_{\pi,t}(s,a)$ is better
- With $v^\star$: $\pi_t^\star(s) = \arg\max_a\ r(s,a) + \gamma\sum_{s'}p(s'\mid s,a)\,v_{\pi,t}(s')$ $\Rightarrow$ **needs the model** $p$ (unlike $q$)

## Bellman equations

**Key recursion:** $G_t = R_{t+1} + \gamma G_{t+1}$ (+ tower property + Markov property).

**Bellman equation (v):**

$$
\begin{aligned}
v_{\pi,t}(s) =& \mathbb{E}_\pi[G_t \mid S_t = s] \\
=& \mathbb{E}_\pi[R_{t+1} + \gamma G_{t+1} \mid S_t = s] \\
=& \mathbb{E}_\pi[R_{t+1} + \gamma \mathbb{E}_\pi[G_{t+1} \mid S_{t+1}] \mid S_t = s] \\
=& \cdots \\
=& \mathbb{E}_\pi[R_{t+1} + \gamma v_{\pi,t+1}(S_{t+1}) \mid S_t = s] \\
=& \sum_a \pi(a\mid s)\Big[r(s,a) + \gamma\sum_{s'}p(s'\mid s,a)\,v_{\pi,t+1}(s')\Big] \quad \text{(for continuing tasks, $v_\pi$ is independent of $t$)}
\end{aligned}
$$

$\Rightarrow$ value = immediate reward + discounted value of next state ("cost-to-go" in control). Continuing task: $v_\pi(s) = \mathbb{E}_\pi[R_{t+1}+\gamma v_\pi(S_{t+1})\mid S_t=s]$, $v_\pi$ is its **unique** solution (linear system, direct solve $O(|\mathcal{S}|^3)$).

**Bellman equation (q):**

$$
q_{\pi,t}(s,a) = r(s,a) + \gamma\sum_{s'}p(s'\mid s,a)\sum_{a'}\pi(a'\mid s')\,q_{\pi,t+1}(s',a') = \mathbb{E}\big[R_{t+1} + \gamma v_{\pi,t+1}(S_{t+1}) \mid s,a\big]
$$

## Planning: dynamic programming

**Policy evaluation:** Iterate $v_{k+1}(s) = \mathbb{E}_\pi[R_{t+1}+\gamma v_k(S_{t+1})\mid S_t=s]$.

**Contraction:**

$$
\max_s|v_{k+1}(s)-v_\pi(s)| = \gamma\max_s\big|\mathbb{E}_\pi[v_k(S_{t+1})-v_\pi(S_{t+1})\mid S_t=s]\big| \le \gamma\max_s|v_k(s)-v_\pi(s)|
$$

$\Rightarrow v_k \to v_\pi$, but **requires the transition dynamics**.

**Policy improvement:**
- **Thm:** $\pi'(s) = \arg\max_a q_\pi(s,a) \Rightarrow v_{\pi'}(s) \ge v_\pi(s)\ \forall s$ (sufficient: $q_\pi(s,\pi'(s)) \ge v_\pi(s)$).
- **Proof:** $v_\pi(s) = \mathbb{E}_{a\sim\pi}[q_\pi(s,a)] \le \max_a q_\pi(s,a) = q_\pi(s,\pi'(s)) = \mathbb{E}_{\pi'}[R_{t+1}+\gamma v_\pi(S_{t+1})\mid S_t=s]$, recurse on $v_\pi(S_{t+1})$: $v_\pi(s) \le \mathbb{E}_{\pi'}[R_{t+1}+\gamma R_{t+2}+\gamma^2 v_\pi(S_{t+2})\mid s] \le \dots \le \mathbb{E}_{\pi'}[G_t\mid S_t=s] = v_{\pi'}(s)$ $\blacksquare$

**Policy iteration and value iteration:**
- **Policy iteration:** $\pi^{(0)}=\mathrm{Unif}(\mathcal{A})$, alternate
  - evaluation: $v_{k+1}(s) = \mathbb{E}_{\pi_k}[R_{t+1}+\gamma v_k(S_{t+1})\mid S_t=s]$
  - improvement: $\pi_{k+1}(s) = \arg\max_a \mathbb{E}[R_{t+1}+\gamma v_{k+1}(S_{t+1})\mid S_t=s, A_t=a]$
- **Value iteration** (one evaluation step per improvement): $v_{k+1}(s) = \max_a \mathbb{E}[R_{t+1}+\gamma v_k(S_{t+1})\mid S_t=s, A_t=a]$

**Bellman optimality:** $v^\star_t(s) = \max_\pi v_{\pi,t}(s)$, $q^\star_t(s,a) = \max_\pi q_{\pi,t}(s,a)$. Then $v^\star_t(s) = \max_a q^\star_t(s,a)$ and

$$
v^\star_t(s) = \max_a \mathbb{E}\big[R_{t+1}+\gamma v^\star_{t+1}(S_{t+1})\mid s,a\big],
\qquad
q^\star_t(s,a) = \mathbb{E}\big[R_{t+1}+\gamma\max_{a'}q^\star_{t+1}(S_{t+1},a')\mid s,a\big]
$$

Moreover $v^\star = v_{\pi^\star}$, $q^\star = q_{\pi^\star}$ for $\pi^\star(s)=\arg\max_a q^\star(s,a)$. "Proof": the optimal Bellman operator is a $\gamma$-contraction in $\|\cdot\|_\infty$ $\Rightarrow$ Banach fixed point theorem.
