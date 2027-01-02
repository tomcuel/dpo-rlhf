# Sec. 3: Preliminaries (the RLHF pipeline)

[← index](README.md) · pp. 3–4 · Eq. 1–3

### Summary
The paper restates the RLHF pipeline of Ziegler et al. [51] (also [40, 1, 28]) in three phases.
1. **SFT:** fine-tune a pretrained LM on high-quality task data, giving $\pi^{\text{SFT}}$.
2. **Reward modelling:** sample answer pairs $(y_1,y_2)\sim\pi^{\text{SFT}}(\cdot\mid x)$, and humans label $y_w\succ y_l$. The labels are assumed to come from a latent reward $r^*$ through the **Bradley-Terry** model (**Eq. 1**); Plackett-Luce is mentioned for rankings. A reward model $r_\phi$ is then fit by maximum likelihood, which is binary classification (**Eq. 2**). In practice $r_\phi$ is the SFT model plus a linear head producing a scalar, and rewards are normalized so that $\mathbb{E}_{x,y\sim\mathcal{D}}[r_\phi(x,y)]=0$ "for all $x$".
3. **RL fine-tuning:** maximize the learned reward minus β times the KL to $\pi_{\text{ref}}=\pi^{\text{SFT}}$ (**Eq. 3**), with $\pi_\theta$ initialized to $\pi^{\text{SFT}}$. The KL keeps the policy where $r_\phi$ is accurate, keeps diversity, and prevents mode collapse. Because generation is discrete, the objective isn't differentiable, so it is optimized with RL. The standard approach plugs in the reward $r_\phi(x,y)-\beta(\log\pi_\theta(y\mid x)-\log\pi_{\text{ref}}(y\mid x))$ and uses PPO.

### Key equations, with the steps the paper skips

**(a) Bradley-Terry as a sigmoid (Eq. 1).** Divide the numerator and denominator by $e^{r^*(x,y_1)}$:
$$p^*(y_1\succ y_2\mid x)=\frac{e^{r^*_1}}{e^{r^*_1}+e^{r^*_2}}=\frac{1}{1+e^{-(r^*_1-r^*_2)}}=\sigma\big(r^*(x,y_1)-r^*(x,y_2)\big).$$
Only the **difference** of rewards matters. This is the root of Lemma 1, and of the cancellation of $Z(x)$ in Sec. 4.

**(b) Eq. 2 is maximum likelihood.** Each label is a Bernoulli draw with probability $\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))$ of the observed outcome. For i.i.d. pairs,
$$\log\prod_i p_\phi\big(y_w^{(i)}\succ y_l^{(i)}\mid x^{(i)}\big)=\sum_i\log\sigma\big(r_\phi(x^{(i)},y_w^{(i)})-r_\phi(x^{(i)},y_l^{(i)})\big),$$
and minimizing the negative average gives $\mathcal{L}_R$. This is logistic regression where the "logit" is the reward difference.

**(c) Gradient of Eq. 2.** This previews DPO's weighting. Write $\Delta=r_\phi(x,y_w)-r_\phi(x,y_l)$ and use $(\log\sigma)'(u)=1-\sigma(u)=\sigma(-u)$:
$$\nabla_\phi\mathcal{L}_R=-\mathbb{E}_{\mathcal{D}}\big[\sigma(-\Delta)\,\big(\nabla_\phi r_\phi(x,y_w)-\nabla_\phi r_\phi(x,y_l)\big)\big].$$
Pairs the model already orders correctly ($\Delta\gg0$) get almost no weight. DPO's gradient (Sec. 4) is **this same formula** with $r_\phi$ replaced by $\hat r_\theta=\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$.

**(d) From Eq. 3 to the "standard approach" reward.** For a fixed $x$,
$$\mathbb{E}_{y\sim\pi_\theta}[r_\phi]-\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})=\mathbb{E}_{y\sim\pi_\theta}\Big[\underbrace{r_\phi(x,y)-\beta\log\tfrac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}}_{r(x,y)}\Big],$$
by the definition $\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})=\mathbb{E}_{y\sim\pi}[\log\frac{\pi}{\pi_{\text{ref}}}]$.

**(e) Is it legitimate to treat this penalty as a reward in REINFORCE?** It depends on θ, so you have to check. By the product rule and the log trick,
$$\nabla_\theta\,\mathbb{E}_{\pi_\theta}\Big[\log\tfrac{\pi_\theta}{\pi_{\text{ref}}}\Big]=\mathbb{E}_{\pi_\theta}\Big[\nabla_\theta\log\pi_\theta\cdot\log\tfrac{\pi_\theta}{\pi_{\text{ref}}}\Big]+\underbrace{\mathbb{E}_{\pi_\theta}[\nabla_\theta\log\pi_\theta]}_{=0\ \text{(score has zero mean)}}.$$
So REINFORCE with $r$ as the "reward" (held fixed inside the score-function estimator) gives the exact gradient of Eq. 3 (⚠️ my derivation, not in the paper).

**(f) The normalization doesn't change the optimum.** Replacing $r_\phi$ by $r_\phi+f(x)$ leaves Eq. 1–2 unchanged by (a), and leaves the optimal policy of Eq. 3 unchanged (Lemma 2, Sec. 5). It only lowers the variance of the policy gradient, like a baseline.

### 🔗 Links to the course (see `../course_recap/`)
- **Lesson 1:** reward design ("human preference (LLMs)"), and the episodic task with reward only at the end.
- **Lesson 2:** "θ is only in $p_\theta$" corresponds to the paper's "not differentiable"; the score-has-zero-mean lemma is used in (e).
- **Lesson 3, baselines:** $\mathbb{E}[r_\phi]=0$ normalization ≈ a constant baseline (b), and $f(x)$ is a state-dependent baseline. Both leave the gradient unbiased and change only its variance.
- **Lesson 3, on-policy distribution $\nu$:** "the reward model is accurate only where it was trained" is the paper's reason for the KL.
- **Lesson 4 and the next lesson:** PPO = actor-critic + IS ratios + clipping.

### What to remember for the talk
- Three boxed equations: **Eq. 1** (Bradley-Terry), **Eq. 2** (reward-model loss), **Eq. 3** (the KL-regularized objective). Eq. 3 is the objective DPO keeps; only the solver changes.
- **β** controls the trade-off: β → 0 means pure reward maximization (reward hacking risk), and large β means staying at $\pi_{\text{ref}}$.
- The reward model is only defined **up to $f(x)$**. Keep this in mind: it becomes Lemma 1, and it is what Theorem 1 exploits.

### Likely jury questions
1. "Why the reverse KL $\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$ and not $\mathrm{KL}(\pi_{\text{ref}}\,\|\,\pi_\theta)$?" → The reverse KL is an expectation under $\pi_\theta$, so it can be estimated from the policy's own samples and turned into a per-sample reward penalty (d). It is also what makes the closed form $\pi^*\propto\pi_{\text{ref}}e^{r/\beta}$ possible (Sec. 4). It is **mode-seeking**: $\pi_\theta$ may drop some modes of $\pi_{\text{ref}}$ but must not put mass where $\pi_{\text{ref}}$ has almost none (⚠️ standard fact, not stated in the paper; other divergences are studied in [15], a candidate for W3).
2. "Why Bradley-Terry? Is it realistic?" → It is the standard choice, it is the maximum-likelihood model behind logistic regression on reward differences, and it extends to rankings (Plackett-Luce). Its assumptions: a single scalar reward, transitivity, noise with a fixed logistic shape, and annotators who all share the same $r^*$. All of these are possible critique points.
3. "Why initialize the reward model from the SFT model?" → So that it already "understands" the text distribution it scores. The paper just cites [51] for this. (⚠️ the justification is my paraphrase.)

### What you should verify yourself
- ⚠️ unverified: the sentence "normalize the rewards, such that $\mathbb{E}_{x,y\sim\mathcal{D}}[r_\phi(x,y)]=0$ for all $x$" is ambiguous. One reading is a global constant shift; another is a per-prompt shift. Check how [51] / [40] actually normalize.
- Derivation (e) is mine. Redo it by hand. It is short and a good test of lesson 2.
- Remember for the experiments: the reward-model pairs are supposed to come from $\pi^{\text{SFT}}$. In TL;DR, the preferences were collected on samples from "a different, but similarly-trained, SFT model" (Sec. 6). That is a distribution shift the theory doesn't cover.
