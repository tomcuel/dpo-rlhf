# Lesson 6 — Modern policy gradient (NPG, TRPO, PPO), constrained RL

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, §5.6), converted to markdown (worked examples, long proofs and figures left out).

## Modern policy gradient : NPG, TRPO, PPO

**Parameter space vs. policy space:** a small step along $\nabla_\theta V$ keeps $\theta$ close, but $\pi_\theta$ and $\pi_{\theta'}$ can behave very differently even if $\|\theta-\theta'\|$ is small (nonlinear parametrizations, NN) $\Rightarrow$ control the update in **policy space**.

**Lemma (performance difference, PDL):** for any policies $\pi$, $\pi'$, with the advantage $a_\pi(s,a) = q_\pi(s,a)-v_\pi(s)$,

$$
\boxed{
V(\pi') - V(\pi) = \mathbb{E}_{\pi'}\Big[\sum_{t=0}^{\infty}\gamma^t a_\pi(S_t,A_t)\Big]
}
$$

**From the PDL to a usable objective:** with the discounted occupation measure $d_\pi(s) = (1-\gamma)\sum_{t\ge0}\gamma^tP(S_t=s\mid\pi)$ (the $\rho_\theta$ of the PG theorem, averaged over $s_0$), and importance sampling on the action,

$$
V(\pi')-V(\pi) = \frac{1}{1-\gamma}\,\mathbb{E}_{S\sim d_{\pi'},\,A\sim\pi}\Big[\frac{\pi'(A\mid S)}{\pi(A\mid S)}a_\pi(S,A)\Big] \approx \frac{1}{1-\gamma}\,\mathbb{E}_{S\sim \mathbf{d_\pi},\,A\sim\pi}\Big[\frac{\pi'(A\mid S)}{\pi(A\mid S)}a_\pi(S,A)\Big] \triangleq L_\pi(\pi')
$$

The only approximation is $d_{\pi'}\approx d_\pi$, and its error is controlled by the KL:

$$
\big|V(\pi')-V(\pi)-L_\pi(\pi')\big| \le C\sqrt{\mathbb{E}_{S\sim d_\pi}\big[\mathrm{KL}(\pi'(\cdot\mid S)\,\|\,\pi(\cdot\mid S))\big]}
$$

**Trust region problem:** $\delta$ controls the quality of the approximation,

$$
\boxed{
\theta_{k+1}\in\arg\max_\theta\ L_{\pi_{\theta_k}}(\pi_\theta) = \mathbb{E}_{\pi_{\theta_k}}\Big[\sum_{t}\gamma^t\frac{\pi_\theta(A_t\mid S_t)}{\pi_{\theta_k}(A_t\mid S_t)}a_{\pi_{\theta_k}}(S_t,A_t)\Big] \ \text{ s.t. }\ \mathbb{E}_{S\sim d_{\pi_{\theta_k}}}\big[\mathrm{KL}(\pi_\theta(\cdot\mid S)\,\|\,\pi_{\theta_k}(\cdot\mid S))\big]\le\delta
}
$$

**Natural policy gradient (NPG):** not convex in $\theta$ $\Rightarrow$ approximate locally, objective at order 1 and constraint at order 2 (the KL is minimal, $=0$, at $\theta_k$: no first-order term):

$$
\max_\theta\ g_{\theta_k}^\top(\theta-\theta_k) \ \text{ s.t. }\ \tfrac12(\theta-\theta_k)^\top H_{\theta_k}(\theta-\theta_k)\le\delta \quad\Rightarrow\quad \boxed{\theta_{k+1} = \theta_k + \alpha_k\,H_{\theta_k}^{-1}g_{\theta_k}}, \quad \alpha_k = \sqrt{\frac{2\delta}{g_{\theta_k}^\top H_{\theta_k}^{-1}g_{\theta_k}}}
$$
- $g_{\theta_k} = \nabla_\theta L_{\pi_{\theta_k}}(\pi_\theta)|_{\theta_k} = \mathbb{E}_{\pi_{\theta_k}}\big[\sum_t\gamma^ta_{\pi_{\theta_k}}(S_t,A_t)\nabla_\theta\log\pi_{\theta_k}(A_t\mid S_t)\big]$ = the usual **policy gradient** (advantage baseline)
- $H_{\theta_k} = \mathbb{E}_{\pi_{\theta_k}}\big[\nabla_\theta\log\pi_{\theta_k}(A\mid S)\nabla_\theta\log\pi_{\theta_k}(A\mid S)^\top\big]$ = **Fisher information matrix** = Hessian of the KL: only first-order derivatives of $\log\pi$ are needed

**TRPO (Trust Region Policy Optimization)** = NPG made practical:
- **conjugate gradient:** never invert $H$, solve $Hp=g$ (minimum-norm solution if $H$ is singular) in the Krylov subspace $\mathrm{span}\{g,Hg,H^2g,\dots\}$, only needs Hessian-vector products, sensitive to the conditioning of $H$
- **backtracking line search:** the quadratic model of the KL may be too optimistic $\Rightarrow$ try $\theta_{k+1} = \theta_k+\alpha_pp_k$ and shrink $\alpha_p\leftarrow\beta\alpha_p$ ($\beta<1$) **until** the true KL is $\le\delta$ **and** $L_{\pi_{\theta_k}}(\pi_{\theta_{k+1}})\ge0$

**PPO with KL penalty:** $\theta_{k+1}\in\arg\max_\theta L_{\pi_{\theta_k}}(\pi_\theta)-\beta_k\,\mathbb{E}_{S\sim d_{\pi_{\theta_k}}}[\mathrm{KL}(\pi_\theta\,\|\,\pi_{\theta_k})]$. Not equivalent to the constraint (non-convex, strong duality may fail), but motivated by:

**Prop (lower bound):** $V(\pi')-V(\pi) \ge L_\pi(\pi') - C\max_s\mathrm{KL}(\pi'(\cdot\mid s)\,\|\,\pi(\cdot\mid s))$,  $C = \frac{4\gamma\varepsilon}{(1-\gamma)^2}$,  $\max_{s,a}|a_\pi(s,a)|\le\varepsilon$.

**PPO with clipped objective** (the common version, $\epsilon=0.2$): with $w_t(\theta) = \frac{\pi_\theta(A_t\mid S_t)}{\pi_{\theta_k}(A_t\mid S_t)}$,

$$
\boxed{
\theta_{k+1}\in\arg\max_\theta\ \mathbb{E}_{\pi_{\theta_k}}\Big[\sum_t\gamma^t\min\big(w_t(\theta)\,a_{\pi_{\theta_k}}(S_t,A_t),\ \mathrm{clip}(w_t(\theta),1-\epsilon,1+\epsilon)\,a_{\pi_{\theta_k}}(S_t,A_t)\big)\Big]
}
$$
- $a>0$: no more gain once $w_t>1+\epsilon$; $a<0$: no more gain once $w_t<1-\epsilon$. The $\min$ keeps the penalty when the policy moved in the **wrong** direction

## Constrained RL

**Constrained MDP:** one reward $r_0$ to maximize, $m$ rewards $r_i:\mathcal{S}\times\mathcal{A}\to[0,B]$ with a required level $c_i$:

$$
P^\star = \max_{\pi\in\mathcal{P}(\mathcal{S})} V_0(\pi) \quad\text{s.t.}\quad V_i(\pi)\ge c_i,\ i=1,\dots,m, \qquad V_i(\pi) = \mathbb{E}_\pi\Big[\frac1T\sum_{t=0}^{T-1}\gamma^tr_i(s_t,a_t)\Big]
$$

**Why not a penalty ?** $\max_\pi V_0(\pi)+\sum_i\lambda_iV_i(\pi)$ is plain RL with reward $r_\lambda = r_0+\sum_i\lambda_ir_i$ (reward shaping), but there may be **no** $\lambda$ whose solution is both optimal and feasible, and even if there is one, it is hard to find.  
**Prop (RL $\subsetneq$ CRL):** some tasks cannot be unambiguously described by a single reward.

**CMDP duality:** Lagrangian $\mathcal{L}(\pi,\lambda) = V_0(\pi)+\sum_i\lambda_i(V_i(\pi)-c_i)$ and dual problem $D^\star = \min_{\lambda\succeq0}\max_\pi\mathcal{L}(\pi,\lambda)$.

**Thm (strong duality):** if there is $\pi^\dagger$ with $V_i(\pi^\dagger)>c_i$ for all $i$ (Slater), then $\boxed{D^\star = P^\star}$, although $V_0$ and $V_i$ are **not** concave in $\pi$.

**With parametrized policies:** $\{\pi_\theta\}$ is not convex $\Rightarrow$ a **duality gap** appears, but it is small for rich parametrizations.  
**Thm:** if $\pi_\theta$ is $\nu$-universal ($\min_\theta\max_s\int_\mathcal{A}|\pi(a\mid s)-\pi_\theta(a\mid s)|\,da\le\nu$ for all $\pi$), then

$$
P^\star-D^\star_\theta \ \le\ \frac{1+\|\lambda^\star_\nu\|_1}{1-\gamma}\,B\,\nu \qquad \text{(richness }\nu\text{, difficulty of the requirements }\lambda^\star_\nu\text{, horizon }\gamma\text{)}
$$

**Primal-dual algorithm (dual CRL):** alternate, with $\{s_t,a_t\}\sim\pi_{\theta_k}$,
- **primal** = plain RL with reward $r_{\lambda_k} = r_0+\lambda_kr_1$: $\theta_{k+1} = \theta_k+\eta\,\big[\frac1T\sum_t\gamma^tr_{\lambda_k}(s_t,a_t)\big]\nabla_\theta\log\pi_\theta(a_0\mid s_0)$
- **dual** = policy evaluation: $\lambda_{k+1} = \big[\lambda_k-\eta\big(\frac1T\sum_t\gamma^tr_1(s_t,a_t)-c_1\big)\big]_+$

**Guarantees:** the **sequence** of states and actions generated by dual CRL is a.s. feasible, $\lim\frac1T\sum_tr_i(s_t,a_t)\ge c_i$, and near-optimal, $\lim\mathbb{E}\big[\frac1T\sum_tr_0(s_t,a_t)\big]\ge P^\star-\frac{\eta B^2}{2}$ (exact maximization, $\nu=0$).  
**But** we do not get an optimal policy $\pi^\star$: the Lagrangian maximizers $\pi^\dagger(\lambda_k)$ keep **switching** as $\lambda_k$ oscillates, feasible only **on average**. In the monitoring task, $\pi^\dagger(\lambda_k)$ visits $R_1$, then $R_2$...

**State-augmented CRL:** if the switching is what solves the problem, put $\lambda$ in the state, $\tilde s = (s,\lambda)$:
- **training:** learn a family of policies $\pi^\dagger_\theta(s,\lambda)$ maximizing the Lagrangian reward $r_\lambda$ for all (fixed) $\lambda$ (unconstrained RL)
- **deployment:** run $a_t\sim\pi^\dagger_\theta(s_t,\lambda_k)$ for $T_0$ steps, then update $\lambda_{k+1} = \big[\lambda_k-\frac{\eta}{T_0}\sum_{t=kT_0}^{(k+1)T_0-1}(r_1(s_t,a_t)-c_1)\big]_+$

$\Rightarrow$ the dual update continues at deployment, and the policies $\pi^\dagger(\lambda_k)$ act as "samples" from $\pi^\star$.
