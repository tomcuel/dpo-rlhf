# Sec. 4: Direct Preference Optimization (the core)

[← index](README.md) · pp. 4–5 + App. A.1, A.2, A.4, B · Eq. 4–7

### Summary
The goal is to solve the RLHF problem (Eq. 3) without fitting a separate reward model and without RL. There are three moves.
1. **Closed form.** For any reward $r$, the optimum of the KL-regularized objective is $\pi_r\propto\pi_{\text{ref}}\,e^{r/\beta}$ (**Eq. 4**, derived in App. A.1). This was already known [31, 30, 19, 15], but the normalizer $Z(x)$ is too expensive to compute.
2. **Change of variables.** Invert Eq. 4 so the **reward is written in terms of its optimal policy** (**Eq. 5**). Applied to the true reward $r^*$ and its optimal policy $\pi^*$, and plugged into Bradley-Terry, **$Z(x)$ cancels** because BT only uses reward differences (**Eq. 6**, App. A.2).
3. **Maximum likelihood on the policy.** Replace $\pi^*$ by a parametrized $\pi_\theta$ and maximize the likelihood of the preference data: this is the **DPO loss (Eq. 7)**, a binary cross-entropy, exactly like the reward-model loss Eq. 2 but with the implicit reward $\hat r_\theta=\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$.

The **gradient** raises $\log\pi_\theta(y_w)$ and lowers $\log\pi_\theta(y_l)$, weighted by how **wrongly** the implicit reward currently orders the pair. Without this weight the model degenerates (Table 3). **Pipeline:** sample $y_1,y_2\sim\pi_{\text{ref}}(\cdot\mid x)$, have them labelled, then minimize Eq. 7. Take $\pi_{\text{ref}}=\pi^{\text{SFT}}$ when it exists; otherwise fine-tune on the preferred answers $y_w$ ("Preferred-FT") to reduce the distribution shift. Hyperparameters are in App. B.

### Key equations, every step

**Step 1: closed form of the KL-regularized optimum (Eq. 4, App. A.1).**
*Assumption:* the policy class is **non-parametric** (App. A.1: "a general non-parametric policy class"). Then the objective splits over $x$ and $\pi(\cdot\mid x)$ can be chosen separately for each prompt.
For a fixed $x$, with $\beta>0$:
$$
\begin{aligned}
\max_\pi\ \mathbb{E}_{y\sim\pi}\Big[r(x,y)-\beta\log\tfrac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\Big]
&= -\beta\,\min_\pi\ \mathbb{E}_{y\sim\pi}\Big[\log\tfrac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}-\tfrac1\beta r(x,y)\Big] && \text{(factor out }-\beta\text{, so max becomes min)}\\
&= -\beta\,\min_\pi\ \mathbb{E}_{y\sim\pi}\Big[\log\tfrac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}}\Big] && (\tfrac1\beta r=\log e^{r/\beta})\\
&= -\beta\,\min_\pi\ \mathbb{E}_{y\sim\pi}\Big[\log\tfrac{\pi(y\mid x)}{\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}}-\log Z(x)\Big] && \text{(multiply and divide by }Z(x))\\
&= -\beta\,\min_\pi\ \Big[\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\big)-\log Z(x)\Big],
\end{aligned}
$$
with $Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}$ and $\pi^*=\frac1Z\pi_{\text{ref}}e^{r/\beta}$.
- $\pi^*$ is a valid distribution: it is $\ge0$ and sums to 1 by the choice of $Z$.
- $Z(x)$ does not depend on $\pi$.
- **Gibbs' inequality:** $\mathrm{KL}\ge0$, with equality iff $\pi=\pi^*$.

So $\boxed{\pi_r(y\mid x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\big(\tfrac1\beta r(x,y)\big)}$, and the optimal value is $\beta\log Z(x)$ (the "soft value", Sec. 5.2).

**Step 2: invert (Eq. 5).** Take the log of Eq. 4: $\log\pi_r=\log\pi_{\text{ref}}+\frac1\beta r-\log Z$. Multiply by β and rearrange:
$$r(x,y)=\beta\log\frac{\pi_r(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x).$$
This holds for **any** reward. It needs $\pi_{\text{ref}}(y\mid x)>0$, which is also the assumption of Thm 1 in App. A.6.

**Step 3: Z cancels (Eq. 6, App. A.2).** Apply Step 2 to $(r^*,\pi^*)$ and take the BT difference:
$$r^*(x,y_1)-r^*(x,y_2)=\beta\log\frac{\pi^*(y_1\mid x)}{\pi_{\text{ref}}(y_1\mid x)}-\beta\log\frac{\pi^*(y_2\mid x)}{\pi_{\text{ref}}(y_2\mid x)}+\underbrace{\beta\log Z(x)-\beta\log Z(x)}_{=0}.$$
The two terms are equal because **both answers share the same prompt $x$**. Then $p^*(y_1\succ y_2\mid x)=\sigma(\text{this difference})$, which is Eq. 6 written as $1/(1+\exp(\cdot))$.

**Step 4: the DPO loss (Eq. 7).** Parametrize $\pi^*$ by $\pi_\theta$ and take the negative log-likelihood of $\mathcal{D}$ exactly as in Eq. 2:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta;\pi_{\text{ref}})=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log\sigma\Big(\underbrace{\beta\log\tfrac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}}_{\hat r_\theta(x,y_w)}-\underbrace{\beta\log\tfrac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}}_{\hat r_\theta(x,y_l)}\Big)\Big].$$
*Why this is legitimate, a step the paper only states* ("whose optimal policy is simply $\pi_\theta$"): define $\hat r_\theta=\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$. Its partition function is $Z_\theta(x)=\sum_y\pi_{\text{ref}}e^{\hat r_\theta/\beta}=\sum_y\pi_\theta(y\mid x)=1$. So by Eq. 4 the optimal policy of $\hat r_\theta$ is **exactly $\pi_\theta$**. Fitting $\hat r_\theta$ by MLE **and** solving the RL step therefore happen at the same time. The only remaining question is whether restricting rewards to the form $\beta\log\frac{\pi}{\pi_{\text{ref}}}$ loses generality. It doesn't (up to the equivalence of Sec. 5): that is Theorem 1.

**Step 5: the gradient (Sec. 4, App. A.4).** Write $u=\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)$, so the per-example loss is $\ell=-\log\sigma(u)$.
- $\frac{d}{du}[-\log\sigma(u)]=-\frac{\sigma'(u)}{\sigma(u)}=-\frac{\sigma(u)(1-\sigma(u))}{\sigma(u)}=-(1-\sigma(u))=-\sigma(-u)$.
- $\nabla_\theta u=\beta\big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\big)$, since $\pi_{\text{ref}}$ is fixed.
- Chain rule:
$$\nabla_\theta\mathcal{L}_{\text{DPO}}=-\beta\,\mathbb{E}_{\mathcal{D}}\Big[\underbrace{\sigma\big(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)\big)}_{\text{large when the pair is mis-ordered}}\big(\underbrace{\nabla_\theta\log\pi_\theta(y_w\mid x)}_{\text{raise }y_w}-\underbrace{\nabla_\theta\log\pi_\theta(y_l\mid x)}_{\text{lower }y_l}\big)\Big].$$
Gradient *descent* on $\mathcal{L}$ moves $\theta$ along $+\beta\,\sigma(\cdot)(\nabla\log\pi(y_w)-\nabla\log\pi(y_l))$. The weight lies in $(0,1)$: it is close to 1 when $\hat r_\theta$ ranks $y_l$ above $y_w$, and close to 0 once the pair is well separated. This is the same structure as the reward-model gradient (Sec. 3 recap, item (c)).

**Note: $y_w$ and $y_l$ are swapped in App. A.4 (p. 17).** Eq. 21 prints $-\log\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))$, the opposite of Eq. 7: minimizing it would favour the *rejected* answer. To get the correct derivation, swap $y_w\leftrightarrow y_l$ in three places:

| Where | Printed | Correct |
|---|---|---|
| Eq. 21, inside $\sigma$ | $\hat r_l-\hat r_w$ | $\hat r_w-\hat r_l$ (= Eq. 7) |
| definition of $u$, below Eq. 22 | $\hat r_l-\hat r_w$ | $\hat r_w-\hat r_l$ |
| last line, inside $\sigma$ only | $\sigma(\hat r_w-\hat r_l)$ | $\sigma(\hat r_l-\hat r_w)$ (= Sec. 4) |

Do **not** swap the bracket $\nabla_\theta\log\pi(y_w\mid x)-\nabla_\theta\log\pi(y_l\mid x)$ of the last line: it is already correct. Eq. 22 itself, $-\mathbb{E}\big[\frac{\sigma'(u)}{\sigma(u)}\nabla_\theta u\big]$, is also correct. With these swaps, A.4 matches Step 5, Eq. 7, Sec. 4 and the code of App. B, so the DPO method itself is not affected.

**Implementation (App. B):** `losses = -F.logsigmoid(beta * (pi_logratios - ref_logratios))`, where `pi_logratios = log π_θ(y_w) − log π_θ(y_l)`, and the implicit rewards `beta * (pi_logps - ref_logps).detach()` are logged for monitoring. Each `logps` is the **sum** of token log-probabilities of the answer (not the mean); see the lesson 2 recap.

### 🔗 Links to the course (see `../course_recap/`)
- **Lesson 1, policy improvement:** $\arg\max_a q$ becomes the softmax $\pi_{\text{ref}}e^{r/\beta}$, a "soft greedy" step. As β → 0 it becomes greedy over the support of $\pi_{\text{ref}}$.
- **Lesson 2, score function and REINFORCE:** DPO's gradient is a difference of scores, like REINFORCE, but on a fixed dataset with a bounded weight instead of a sampled return. The softmax "normalization may be hard to compute" is exactly $Z(x)$ over all texts.
- **Lesson 3, baselines:** $\beta\log Z(x)$ depends only on the state $x$, so it plays the role of a baseline/value. Pairwise comparison removes it exactly; in PG it would only reduce variance.
- **Lesson 4, IS:** $\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ is the log of the trajectory importance weight between $\pi_\theta$ and $\pi_{\text{ref}}$ (the dynamics cancel). DPO uses it inside a sigmoid, not as a multiplicative weight. It is offline with no IS correction.
- **Logistic regression / MLE:** Eq. 7 is Eq. 2 under a change of variables, so it "enjoys certain theoretical properties, such as consistencies under suitable assumption" [4].

### What to remember for the talk
- **The derivation slide** (Steps 1–4) is the heart of the talk: closed form → invert → Z cancels → MLE. Every member must be able to redo it at the board.
- **The gradient slide:** "increase $y_w$, decrease $y_l$, weighted by how wrong the implicit reward is". Pair it with Table 3 (what happens without the weight).
- **The punchline of the title:** $\hat r_\theta=\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ is a reward model, and $\pi_\theta$ is its optimal policy.
- **Practical point for us:** DPO needs $\log\pi_{\text{ref}}(y\mid x)$ for every pair, but $\pi_{\text{ref}}$ is frozen. Its log-probs can be **precomputed once** and stored, so only one model sits in GPU memory during training. Useful on the T4 (⚠️ check that TRL supports this option in the version we use).

### Likely jury questions
1. "Why can you replace $\pi^*$ by $\pi_\theta$ in Eq. 6?" → Because $\pi_\theta$ is exactly the optimal policy of its own implicit reward ($Z_\theta=1$, Step 4). MLE over policies = MLE over rewards of the form $\beta\log\frac{\pi}{\pi_{\text{ref}}}$, and Thm 1 says this family covers every reward class. **Caveat:** this assumes a non-parametric/expressive enough $\pi_\theta$ and exact optimization. With a real network, neither is guaranteed.
2. "What is the role of β in the loss, since there is no explicit KL term?" → β scales the implicit reward. A small β means larger log-ratio changes are needed to separate a pair, so the policy moves farther from $\pi_{\text{ref}}$, consistent with a weaker KL penalty in Eq. 3. The KL is enforced **implicitly** through the parametrization. (⚠️ Make sure this sentence is right using the bandit, by measuring the final KL as a function of β.)
3. "What happens if a preference is deterministic, i.e. the same pair is always labelled $y_w\succ y_l$?" → MLE pushes $u\to+\infty$, i.e. $\pi_\theta(y_l\mid x)/\pi_{\text{ref}}(y_l\mid x)\to0$ whatever β is. The KL regularization then no longer bounds the solution. (⚠️ unverified for the literature: this is the critique of the IPO paper, Azar et al. 2023. Our bandit W1 "deterministic preferences" scenario tests exactly this.)
4. "Does DPO increase the probability of $y_w$?" → Not necessarily. The loss only depends on the **difference** of log-ratios, so both $\log\pi(y_w)$ and $\log\pi(y_l)$ can go down while the margin grows. (⚠️ reported in later work; check it before stating it, and track it in W1 as CLAUDE.md suggests.)

### What you should verify yourself
- The step "$\pi_\theta$ is the optimal policy of $\hat r_\theta$ because $Z_\theta=1$" is implicit in Sec. 4 ("whose optimal policy is simply $\pi_\theta$") and in Eq. 9 (Sec. 5.1). Check that you agree with my reading.
- ⚠️ unverified: the consistency results of [4] (Bong & Rinaldo) are for the Bradley-Terry-Luce model over a **finite set of items**. Whether they transfer to a neural reparametrization over all texts is not argued in the paper.
- Our implementation (W2) must use **summed** token log-probs over the answer only, without the prompt, like App. B's `pi_logps` ("policy logprobs, shape (B,)"). ⚠️ The paper's snippet doesn't show how `pi_logps` is computed; check it in the released code.
