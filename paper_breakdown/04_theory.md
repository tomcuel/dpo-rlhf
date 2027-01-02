# Sec. 5: Theoretical analysis (5.1, 5.2) with App. A.5–A.6

[← index](README.md) · pp. 5–6 + App. A.3, A.5, A.6 · Def. 1, Lemmas 1–2, Thm 1, Prop. 1, Eq. 8–10

### Summary
**5.1** justifies the reparametrization. In Eq. 7 we fit a Bradley-Terry model whose reward has the form $\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$. Does that restrict the rewards we can learn? Rewards that differ by a function of the prompt only are declared **equivalent** (**Def. 1**). **Lemma 1:** equivalent rewards induce the same preference distribution under Plackett-Luce / Bradley-Terry. **Lemma 2:** they induce the same optimal policy for the KL-regularized problem. So only the **class** of a reward matters. **Theorem 1:** every class contains a reward of the form $\beta\log\frac{\pi}{\pi_{\text{ref}}}$, obtained by the "projection" $f$ (**Eq. 8**) that subtracts $\beta\log Z(x)$. **Proposition 1** (App. A.6) shows this representative is **unique**. **Eq. 9** says the representative is the one whose partition function equals 1.

**5.2** uses the same framework to diagnose PPO. Minimizing $\mathrm{KL}(\pi_\theta\,\|\,\pi^*)$ gives the RLHF objective with the reward replaced by its normalized version (**Eq. 10**). The normalizer $\beta\log Z(x)$ is a "soft value function" that doesn't change the optimum, but without it the policy gradient has high variance. PPO must estimate it (a value function, or a one-sample human-completion baseline). DPO's reward needs no baseline.

### Proofs: idea first, then the steps

**Def. 1 is an equivalence relation.** $r\sim r'\iff r-r'=f(x)$ for some $f$.
- Reflexive: $f=0$.
- Symmetric: use $-f$.
- Transitive: $f+g$.

**Lemma 1 (same preferences).**
*Idea:* a softmax doesn't change when the same constant is added to all its inputs, and every factor of Plackett-Luce compares answers **to the same prompt**.
*Steps (App. A.5):* let $r'=r+f(x)$. In each Plackett-Luce factor,
$$\frac{e^{r'(x,y_{\tau(k)})}}{\sum_{j\ge k}e^{r'(x,y_{\tau(j)})}}=\frac{e^{f(x)}e^{r(x,y_{\tau(k)})}}{e^{f(x)}\sum_{j\ge k}e^{r(x,y_{\tau(j)})}}=\frac{e^{r(x,y_{\tau(k)})}}{\sum_{j\ge k}e^{r(x,y_{\tau(j)})}}.$$
The product over $k$ is unchanged, so $p_{r'}=p_r$. Bradley-Terry is the case $K=2$. ∎
*Consequence:* the MLE of Eq. 2 is **not identifiable**. It is only defined up to $f(x)$, the "under-specification" of [32]. Identifiability constraints are needed for guarantees [4].

**Lemma 2 (same optimal policy).**
*Idea:* the same invariance, applied to the softmax of Eq. 4.
*Steps:* by Eq. 4,
$$\pi_{r'}(y\mid x)=\frac{\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}\,e^{f(x)/\beta}}{e^{f(x)/\beta}\sum_{y'}\pi_{\text{ref}}(y'\mid x)\,e^{r(x,y')/\beta}}=\pi_r(y\mid x).$$
$e^{f(x)/\beta}$ factors out of both the numerator and $Z(x)$ because it doesn't depend on $y$. ∎

**Theorem 1 (no loss of generality).**
*Assumptions (App. A.6):* $\pi_{\text{ref}}(y\mid x)>0$ for all $(x,y)$, and $\beta>0$. Sec. 5.1 only says "mild assumptions".
*Idea:* inside each class, pick the member whose partition function is 1. That member is exactly $\beta\log$(its optimal policy / $\pi_{\text{ref}}$).
*Steps:*
1. Take any $r$, and let $\pi_r$ be its optimal policy (Eq. 4).
2. Eq. 5 gives $r=\beta\log\frac{\pi_r}{\pi_{\text{ref}}}+\beta\log Z(x)$. Note that $Z$ depends on $r$.
3. Define the projection (Eq. 8): $r'(x,y)=f(r;\pi_{\text{ref}},\beta)(x,y)=r(x,y)-\beta\log Z(x)$.
4. Then $r'-r=-\beta\log Z(x)$ is a function of $x$ only, so $r'\in[r]$, and $r'=\beta\log\frac{\pi_r}{\pi_{\text{ref}}}$, which has the required form. ∎

*Complement (App. A.6):* the projection is constant on a class. If $r\sim r'$, Lemma 2 gives $\pi_r=\pi_{r'}$, so $f(r)=\beta\log\frac{\pi_r}{\pi_{\text{ref}}}=f(r')$.

**Proposition 1 (uniqueness of the representative).**
*Idea:* two members of the same class that both have the "policy" form would differ by $f(x)$. Since both policies sum to 1, $f$ must be 0.
*Steps:*
1. Suppose $r=\beta\log\frac{\pi}{\pi_{\text{ref}}}$ and $r'=r+f(x)=\beta\log\frac{\pi'}{\pi_{\text{ref}}}$.
2. Then $\beta\log\frac{\pi e^{f/\beta}}{\pi_{\text{ref}}}=\beta\log\frac{\pi'}{\pi_{\text{ref}}}$, so $\pi'(y\mid x)=\pi(y\mid x)\,e^{f(x)/\beta}$.
3. Sum over $y$: $1=e^{f(x)/\beta}$, so $f(x)=0$ (since $\beta>0$), so $r=r'$. ∎

*Together:* reward classes ↔ policies is a **bijection**. Eq. 9 states the selection rule, $\sum_y\pi_{\text{ref}}e^{r/\beta}=1$.

**Eq. 10 (Sec. 5.2), the steps the paper skips ("with some algebra").** Let $\pi^*=\frac1Z\pi_{\text{ref}}e^{r_\phi/\beta}$. Then
$$
\begin{aligned}
\mathrm{KL}(\pi_\theta\,\|\,\pi^*)&=\mathbb{E}_{\pi_\theta}\big[\log\pi_\theta-\log\pi_{\text{ref}}-\tfrac1\beta r_\phi+\log Z\big]\\
&=-\tfrac1\beta\,\mathbb{E}_{\pi_\theta}\Big[\underbrace{r_\phi-\beta\log Z(x)}_{f(r_\phi,\pi_{\text{ref}},\beta)}-\beta\log\tfrac{\pi_\theta}{\pi_{\text{ref}}}\Big].
\end{aligned}
$$
So $\min_\theta\mathrm{KL}(\pi_\theta\,\|\,\pi^*)\iff\max_\theta$ Eq. 10, since $\beta>0$. This is Eq. 3 with $r_\phi$ replaced by its normalized representative. It has the same optimum, because the difference $-\beta\log Z(x)$ doesn't depend on $\theta$ (Lemma 2).

### 🔗 Links to the course (see `../course_recap/`)
- **Lemma 1–2 ↔ lesson 2 (softmax) and lesson 3 (baselines).** Your softmax policy doesn't change if $f_\theta(s,a)\to f_\theta(s,a)+c(s)$, and $b(s)$ leaves the PG unbiased. The common principle: anything that depends only on the **state** ($x$) doesn't affect the decision among actions ($y$).
- **Eq. 10 ↔ lesson 3, baselines.** $\beta\log Z(x)$ is a state-dependent baseline. It removes variance without changing the optimum.
- **Lesson 3, estimating $v$:** "human completion baseline, essentially a single sample Monte-Carlo estimate" is your MC estimation with $N=1$. "Learned value function… difficult to optimize" is the critic with function approximation (semi-gradient).
- **Lesson 4, advantage:** the DPO reward $r-\beta\log Z(x)$ is "reward minus (soft) value", the soft analogue of $q-v$ (⚠️ my interpretation).
- **Control as inference [22]:** RL as minimizing $\mathrm{KL}(\pi_\theta\,\|\,\pi^*)$. Not in your course; one sentence in the talk is enough.

### What to remember for the talk
- **One theory slide:** Def. 1 → Lemma 1 (preferences only see the class) → Lemma 2 (the optimal policy only sees the class) → Thm 1 (each class has a member of the form $\beta\log\pi/\pi_{\text{ref}}$; unique by Prop. 1). The conclusion: **parametrizing rewards by policies loses nothing**, and gives the optimal policy for free.
- **One sentence for 5.2:** PPO has to estimate the normalizer $\beta\log Z(x)$ (a critic/baseline) to keep the variance low; DPO's parametrization makes it vanish.

### Likely jury questions
1. "Prove Lemma 2 at the board." → Three lines: $e^{f(x)/\beta}$ factors out of the numerator and of $Z$.
2. "If Theorem 1 says there's no loss of generality, why would DPO and PPO+RM give different results in practice?" → Thm 1 is about **representability** only. It assumes a non-parametric policy class (A.1), exact optimization and infinite data. In practice: a finite network, finite offline data (DPO only sees the answers in $\mathcal{D}$, while PPO samples new answers and can use extra unlabelled prompts, Sec. 6.3), and different optimization dynamics.
3. "What exactly is the 'soft value function' here?" → $\beta\log Z(x)=\beta\log\mathbb{E}_{y\sim\pi_{\text{ref}}}[e^{r(x,y)/\beta}]$, the optimal value of the regularized one-step problem. It is a log-sum-exp, a "soft max" of the reward under $\pi_{\text{ref}}$.
4. "Is the reward identifiable?" → Only up to $f(x)$ (Lemma 1). DPO chooses the representative with $Z=1$ (Eq. 9).

### What you should verify yourself
- **Typo in Sec. 5.2:** "π* is the optimal policy from Eq. 7 induced by the reward function $r_\phi$" should say **Eq. 4**. Eq. 7 is the DPO loss; Eq. 4 gives $\pi^*=\frac1Z\pi_{\text{ref}}e^{r_\phi/\beta}$, the policy used above to derive Eq. 10.
- ⚠️ **Hidden assumption in "for some model π":** for $r=\beta\log\frac{\pi}{\pi_{\text{ref}}}$ to be a real-valued reward, you need $\pi(y\mid x)>0$ for every $y$. Policies with zeros correspond to rewards equal to $-\infty$. The bijection is therefore between reward classes and **strictly positive** policies. A softmax LM always satisfies this, but it's worth saying precisely if asked.
- ⚠️ Sec. 5.2 is an **argument**, not a theorem: it explains why PPO *could* be unstable without proving that it is. Present it as such on the slide.
- Check the summation domain: all proofs use $\sum_y$, so $\mathcal{Y}$ (all texts up to a maximum length) is countable/finite. Fine for LMs, but it means the proofs are not written for continuous action spaces.
