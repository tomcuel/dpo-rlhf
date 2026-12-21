# Lesson 5 — RL and LLM post-training

[← index](README.md) · source: your LaTeX notes (`RL.pdf`, §5.5), converted to markdown (worked examples, long proofs and figures left out).

## Transformers 

**Reminder (transformer):** sequence-to-sequence model with attention, feed-forward blocks and residual connections $\rightarrow$ dealt with in other lessons for the details.

## LLMs as policies

**Reminder (LLM):** given a prefix, the network outputs one **logit** per token of the vocabulary $\mathcal{V}$, turned into a distribution by a softmax: text is produced by **sampling** from it (greedy, temperature, top-$k$, top-$p$).

**Logits = policy ?** Yes: with $f_\theta(s)\in\mathbb{R}^{|\mathcal{V}|}$ the logits, the LLM is exactly the **softmax policy** of "NNs in RL" (discrete actions, input $s$, output vector $f_\theta(s)\in\mathbb{R}^{|\mathcal{A}|}$), with score function (cf. policy gradient for episodic tasks)

$$
\pi_\theta(a\mid s) = \frac{\exp[f_\theta(s)]_a}{\sum_{a'\in\mathcal{V}}\exp[f_\theta(s)]_{a'}}, \qquad \nabla_\theta\log\pi_\theta(a\mid s) = \nabla_\theta[f_\theta(s)]_a - \mathbb{E}_{a'\sim\pi_\theta(\cdot\mid s)}\big[\nabla_\theta[f_\theta(s)]_{a'}\big]
$$

**Generation as an episodic MDP:** prompt $x$, answer $y = (y_1,\dots,y_T)$, $y_t\in\mathcal{V}$
- **State:** $s_t = (x, y_{<t})$ = prompt + tokens generated so far (the "sentence fragment" of the intro), $s_0 = x\sim\mu_0$ (distribution of prompts)
- **Action:** $a_t = y_t\in\mathcal{V}$, the next token, $a_t\sim\pi_\theta(\cdot\mid s_t)$
- **Transition:** **deterministic**, $s_{t+1} = (s_t, a_t)$ (concatenation), i.e. $p(s'\mid s,a) = \mathbb{I}(s' = (s,a))$ $\Rightarrow$ the environment is known and trivial, all the randomness comes from the policy
- **Horizon:** episodic, the episode ends with the end-of-sequence token (EOS) or at a maximal length $T_{\max}$, $\gamma = 1$
- **Reward:** only at the end, $R_t = 0$ for $t<T$ and $R_T = r(x,y)$ (reward model / human score), as in tic-tac-toe ("no reward for good moves")

*Consequence:* deterministic transitions $\Rightarrow$ the trajectory $\tau = (s_0,a_0,\dots,s_T)$ and the pair $(x,y)$ are in bijection, and in the trajectory form of the episodic PG all the factors $p(s_{t+1}\mid s_t,a_t)$ are equal to $1$:

$$
p_\theta(\tau) = \mu_0(x)\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}) = \mu_0(x)\,\pi_\theta(y\mid x), \qquad G_t = r(x,y)\ \ \forall t \ \text{(reward-to-go = final reward)}
$$

$\Rightarrow$ the token-level MDP and the **contextual bandit** "context $x$, action $y$ (a whole sequence), reward $r(x,y)$" have the same objective $\mathbb{E}_{x\sim\mu_0,\,y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]$.

**Autoregressive generation:** $\pi_\theta(y\mid x) = \prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})$, so $\log\pi_\theta(y\mid x) = \sum_t\log\pi_\theta(y_t\mid x,y_{<t})$
- **Pros:** efficient, easy to generate
- **Cons:** exposure bias, sequential cost, long-range errors

## Fast inference: vLLM, KV cache

**vLLM:** fast inference / serving engine for LLMs
- **Problem:** generation is limited by the memory of the KV cache (below), not by compute; naive engines reserve one contiguous chunk per request sized for the maximal length $\Rightarrow$ fragmentation, wasted memory, small batches
- **PagedAttention:** store the KV cache in fixed-size **blocks**, not necessarily contiguous, with a block table per sequence, like **virtual memory pages** in an OS $\Rightarrow$ memory allocated on demand, almost no waste

**KV cache:** memory is the bottleneck
- **Idea:** at step $t$, the attention of the new token needs the keys / values of all previous tokens: they do not change (causal mask) $\Rightarrow$ store them instead of recomputing them $\Rightarrow$ each step only processes the new token
- **Cost:** trades compute for memory, linear in the sequence length $T$ and the batch size $B$:

$$
\text{mem}_{KV} = 2\times n_{\text{layers}}\times n_{\text{kv heads}}\times d_{\text{head}}\times T\times B\times\text{bytes per value} \qquad (2 = \text{keys and values})
$$

Three ways to shrink it (gains multiply):
- **smaller entries:** share the KV heads between query heads, **GQA** (8 groups: $8\times$ smaller, 43 GB), **MQA** (one head: $64\times$, 5.4 GB), or cache one compressed latent $c_t = W^{DKV}h_t$ read by all the heads, **MLA** ($28\times$, 12 GB), or lower precision

$\Rightarrow$ in RL, rollouts are long: the size of the KV cache decides how many can run in parallel.

## Mixture of Experts

**MoE:** replace the feed-forward block of a transformer layer by $E$ "experts" $\mathrm{FFN}_1,\dots,\mathrm{FFN}_E$ and a **router** (gating network) that weights them per token:

$$
\mathrm{MoE}(h) = \sum_{i=1}^{E}g_i(h)\,\mathrm{FFN}_i(h), \qquad g(h) = \mathrm{softmax}(W_gh)\in\Delta_E
$$

**Sparse MoE:** keep only the top-$k$ gates ($k\ll E$, e.g. $k = 1$ or $2$), renormalize, and compute only those $k$ experts
- (+) number of parameters $\propto E$, compute per token $\propto k$ $\Rightarrow$ more capacity at (almost) the same cost per token
- ($-$) all experts must sit in memory (memory, again, is the bottleneck), experts can be used unevenly $\Rightarrow$ auxiliary **load-balancing** loss; discrete routing can make training unstable

## Training pipeline: pretraining, SFT, RLHF

**Pipeline:** pretraining $\to$ instruction tuning (SFT) $\to$ RLHF (reward model + RL), with DPO as a shortcut for the last stage with two paradigms: **offline** (no sampling): SFT, preference learning (DPO)  vs.  **online** (sampling, policy gradient): RLHF (reward model), **RLVR** = RL with Verifiable Rewards (correct answer, unit tests: no reward model to hack)

**1. Pretraining:** maximize $\sum_t\log\pi_\theta(w_t\mid w_{<t})$ on a huge corpus = minimize the cross-entropy, i.e. $\mathrm{KL}(p_{\text{data}}\,\|\,\pi_\theta)$ up to a constant. RL view: **imitation** of the "policy" that wrote the corpus, no reward.

**2. SFT / instruction tuning:** same loss on (prompt, good answer) pairs written by humans $\Rightarrow$ $\pi^{\text{SFT}}$. RL view: **behavior cloning** of an expert, the result becomes the reference policy $\pi_{\text{ref}} = \pi^{\text{SFT}}$.

**3. Reward model (Bradley-Terry):** sample $(y_1,y_2)\sim\pi^{\text{SFT}}(\cdot\mid x)$, a human says $y_w\succ y_l$. Assume a latent reward $r^*$ and

$$
p^*(y_1\succ y_2\mid x) = \frac{e^{r^*(x,y_1)}}{e^{r^*(x,y_1)} + e^{r^*(x,y_2)}} = \sigma\big(r^*(x,y_1) - r^*(x,y_2)\big)
$$

then fit $r_\phi$ by maximum likelihood = binary classification:

$$
\mathcal{L}_R(r_\phi) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\big[\log\sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big)\big]
$$

$\Rightarrow$ logistic regression on reward **differences**: $r_\phi$ and $r_\phi + f(x)$ give the same loss (reward only defined up to a function of $x$).

**4. RL fine-tuning with KL regularization:**

$$
\boxed{
\max_{\pi_\theta}\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[r_\phi(x,y)\big] - \beta\,\mathbb{E}_{x\sim\mathcal{D}}\big[\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)\big]
}
$$
- **Why the KL:** $r_\phi$ is only accurate near the distribution it was trained on, and the KL keeps diversity / prevents collapse to a single high-reward answer.
- **Why RL (and not plain backprop):** $y$ is a sequence of discrete samples, $\theta$ only appears in the sampling distribution $\Rightarrow$ the objective is not differentiable through $y$ $\Rightarrow$ log trick / score function.
- **KL per token:** chain rule of the KL + autoregressive factorization:

  $$
  \mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big) = \mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\Big[\sum_t\log\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\text{ref}}(y_t\mid s_t)}\Big]
  $$

  $\Rightarrow$ it fits in the reward of the MDP: $R_t = -\beta\log\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\text{ref}}(y_t\mid s_t)}$ at every token, $+\,r_\phi(x,y)$ at the last one.

## Offline preference learning: DPO

**Idea:** RLHF = fit $r_\phi$ (step 3), then run RL (step 4). DPO skips both: the RL objective has a **closed-form** solution, so the policy itself can play the role of the reward model.

**1. Optimal policy:** for a fixed prompt $x$, define the **Gibbs policy** $\pi^\star(y\mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}$ with $Z(x) = \sum_y\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}$. Regrouping the reward inside the log:

$$
J(\pi) = \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}}) = -\beta\,\mathbb{E}_{y\sim\pi}\Big[\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}}\Big] = -\beta\,\mathrm{KL}(\pi\,\|\,\pi^\star) + \beta\log Z(x)
$$

$Z(x)$ does not depend on $\pi$, and $\mathrm{KL}\ge0$ with equality iff $\pi=\pi^\star$ $\Rightarrow$ $\pi^\star$ is the **unique maximizer** (no RL needed if we knew $r$ and $Z$ !).

**2. Invert (Gibbs policy):** $r(x,y) = \beta\log\frac{\pi^\star(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$. Bradley-Terry only uses $r(x,y_w)-r(x,y_l)$ $\Rightarrow$ the intractable $\beta\log Z(x)$ **cancels** ($Z$ does not depend on $y$ but the goal is to compare two answers for the same prompt).

**3. Parametrize the reward through the policy:** $r_\theta(x,y) := \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$. Its partition function is $Z_\theta(x) = \sum_y\pi_\theta(y\mid x) = 1$, so its optimal policy is **exactly** $\pi_\theta$: maximum likelihood of Bradley-Terry with $r_\theta$ = fitting $\pi_\theta$ directly. No loss of generality, since $r\mapsto\pi^\star_r$ is one-to-one up to a shift $f(x)$, which Bradley-Terry ignores:

$$
\boxed{
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big]
}
$$

**4. What does the gradient do ?** Score functions as in REINFORCE, but on **fixed** data, weighted by how wrongly the implicit reward $r_\theta$ orders the pair:

$$
\nabla_\theta\mathcal{L}_{\text{DPO}} = -\beta\,\mathbb{E}_{(x,y_w,y_l)}\Big[\underbrace{\sigma\big(r_\theta(x,y_l) - r_\theta(x,y_w)\big)}_{\text{large when the pair is mis-ranked}}\big(\underbrace{\nabla_\theta\log\pi_\theta(y_w\mid x)}_{\text{increase }y_w} - \underbrace{\nabla_\theta\log\pi_\theta(y_l\mid x)}_{\text{decrease }y_l}\big)\Big]
$$
- (+) same optimum as KL-regularized RLHF (under Bradley-Terry), simple and stable logistic loss, no reward model, no generation during training, $\beta$ = strength of the KL
- ($-$) **offline / off-policy**: only as good as the coverage of the dataset, can decrease the likelihood of **both** $y_w$ and $y_l$, overfits deterministic preferences ($p\to1$ $\Rightarrow$ log-ratios $\to\infty$, IPO regularizes this), needs pairs

**DPO vs. online RL:** same goal (fine-tune $\pi_\theta$ from a reward signal), two very different settings

<div class="center">

|  | **Single-turn DPO** | **Multi-turn online RL** |
|:---|:---|:---|
| data | fixed pairs, collected once (off-policy) | fresh rollouts of the current policy (on-policy, or nearly) |
| action / reward | whole answer, one implicit reward | one action per turn, sparse reward at the end |
| main difficulty | dataset coverage, overfitting the pairs | credit assignment, variance, off-policyness (async) |
| cost | one forward / backward per pair | generation dominates: long rollouts, KV cache, env calls |

</div>

## Online RL: KL-regularized policy gradient, RLOO

**REINFORCE for LLMs:** terminal reward $\Rightarrow$ $G_t = r(x,y)$ for all $t$, and $\sum_t\nabla_\theta\log\pi_\theta(y_t\mid s_t) = \nabla_\theta\log\pi_\theta(y\mid x)$, so the episodic PG is $\nabla_\theta\mathbb{E}_{y\sim\pi_\theta}[r(x,y)] = \mathbb{E}_{y\sim\pi_\theta}[r(x,y)\nabla_\theta\log\pi_\theta(y\mid x)]$: one answer per prompt is enough, but high variance. What changes with the KL ?

**KL-regularized reward:** the KL is an expectation under the **same** $y\sim\pi_\theta$: $\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}}) = \mathbb{E}_{y\sim\pi_\theta}[\log(\pi_\theta/\pi_{\text{ref}})]$, so both terms merge:

$$
\boxed{
J(\pi_\theta) = \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[R_\beta(x,y)\big], \qquad R_\beta(x,y) = r(x,y) - \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
}
$$

$\Rightarrow$ plain RL with reward $R_\beta$: bonus when $\pi_{\text{ref}}$ gives $y$ more probability than $\pi_\theta$, penalty when $\pi_\theta$ drifts above $\pi_{\text{ref}}$. Where do the samples come from ?
- **Online (on-policy):** $y\sim\pi_\theta(\cdot\mid x)$, completions generated by the **current** policy at every step $\Rightarrow$ the samples follow exactly the distribution in $J$
- **Offline (off-policy):** $y\sim\mu(\cdot\mid x)$, $\mu\ne\pi_\theta$ (fixed dataset, older checkpoint, another model) $\Rightarrow$ the samples do **not** follow the distribution in $J$ (DPO: $\mu$ = whoever wrote the pairs in $\mathcal{D}$)

**Thm (KL-regularized PG):** $R_\beta$ plays the role of the reward, even though it depends on $\theta$:

$$
\boxed{
\nabla_\theta J(\pi_\theta) = \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[R_\beta(x,y)\,\nabla_\theta\log\pi_\theta(y\mid x)\big]
}
$$
- in practice: loss $= -\mathrm{sg}[R_\beta(x,y)]\log\pi_\theta(y\mid x)$ (sg = stop-gradient) $\Rightarrow$ a **reward-weighted SFT** step on the model's own samples
- (+) any reward (verifier, reward model, LLM judge), KL keeps $\pi_\theta$ close to the SFT model
- ($-$) sensitive to $\beta$ (too small: reward hacking, too large: little improvement), high variance, needs on-policy samples

**RLOO (REINFORCE Leave-One-Out):** sample $y_1,\dots,y_G\sim\pi_\theta(\cdot\mid x)$, the baseline of $y_i$ is the mean reward of the others:

$$
\hat g_{\text{RLOO}}(x) = \frac1G\sum_{i=1}^{G}\Big(R_\beta(x,y_i) - \frac{1}{G-1}\sum_{j\ne i}R_\beta(x,y_j)\Big)\nabla_\theta\log\pi_\theta(y_i\mid x)
$$
- **unbiased:** for $j\ne i$, $y_i$ and $y_j$ are independent, so $\mathbb{E}[R_\beta(x,y_j)\nabla_\theta\log\pi_\theta(y_i\mid x)] = \mathbb{E}[R_\beta(x,y_j)]\cdot0 = 0$
- **no critic**: the $G$ samples give the baseline for free. Equivalent form: $R_\beta(x,y_i)-b_i = \frac{G}{G-1}\big(R_\beta(x,y_i) - \mathrm{mean}_jR_\beta(x,y_j)\big)$

## Always a bit off-policy: async RL, importance sampling

**Three policies, do not confuse them:** $\pi_\theta$ (learner, being trained), $\mu\approx\pi_{\text{old}}$ (sampler, generated the tokens), $\pi_{\text{ref}}$ (KL anchor, the SFT model). In practice $\mu\ne\pi_\theta$, for two independent reasons:
- **staleness:** the weights moved since the last sync. Asynchronous training overlaps generation and training, so that no GPU waits
- **numerics:** training and inference engines differ (kernels, precision, quantized KV cache, MoE routing)

**Importance sampling** (cf. off-policy actor-critic): $\nabla_\theta J = \mathbb{E}_{y\sim\mu}\big[\rho(y)\sum_tA\,\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\big]$, $\rho(y) = \prod_t\rho_t$, $\rho_t = \frac{\pi_\theta(y_t\mid x,y_{<t})}{\mu(y_t\mid x,y_{<t})}$. Exact, but a product over thousands of tokens: a per-token KL of $10^{-3}$ over $10^4$ tokens gives $\mathbb{E}_\mu[\log\rho] = -10$, a typical weight of $e^{-10}$ $\Rightarrow$ the variance explodes.  
**Truncated IS (TIS):** per-token weight capped, $\bar\rho_t = \min(\rho_t,C)$, $C\approx2$ $\Rightarrow$ small bias, bounded variance.

## Stabilizing online RL: PPO, GRPO and variants

**PPO for LLMs** (theory: next lesson): one batch with large advantages can push the policy far away, and then the advantages (computed with $\pi_{\text{old}}$) are stale. Clipping removes the incentive to move $\rho_t = \pi_\theta/\pi_{\text{old}}$ outside $[1-\epsilon,1+\epsilon]$:

$$
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_{y\sim\pi_{\text{old}}}\big[\min\big(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)\big], \qquad \hat A_t^{\text{GAE}} = \sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}, \quad \delta_t = r_t + \gamma\hat v_\psi(s_{t+1}) - \hat v_\psi(s_t)
$$

(with $\gamma=\lambda=1$ and a terminal reward: $\hat A_t = r(x,y) - \hat v_\psi(s_t)$, REINFORCE with baseline). Problems on long answers: the critic is a **second LLM-sized network** ($\approx2\times$ memory and compute), its predictions are noisy with binary final rewards, many hyperparameters.

**GRPO (Group Relative Policy Optimization):** drop the critic, sample a **group** $y_1,\dots,y_G\sim\pi_{\text{old}}(\cdot\mid x)$ and use its statistics, $\hat A_i = \frac{r_i-\mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}$:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\Big[\frac1G\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)\Big] - \beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})
$$

**The family:** all are the same REINFORCE estimator $\sum A\,\nabla_\theta\log\pi_\theta$, with different **baseline**, **ratio / clipping** and **aggregation**:

<div class="center">

| Method | Advantage / baseline | Ratio and clipping | Normalization | What it fixes |
|:---|:---|:---|:---|:---|
| RLOO | $r\,-$ leave-one-out mean | none (on-policy) | per sequence | unbiased, minimal |
| PPO | critic $\hat v_\psi$ + GAE | token ratio, clip | per token | stable steps (critic cost) |
| GRPO | $(r-\text{mean})/\text{std}$ | token ratio, clip + KL | $1/|y_i|$ per sequence | no critic |
| GSPO | group mean / std | sequence ratio (geom. mean), clip | per sequence | token noise, MoE instability |
| Dr. GRPO | $r\,-$ group mean (no std) | token ratio, clip | constant | length and difficulty biases |
| DAPO | group mean / std | asymmetric clip | per token (whole batch) | entropy collapse |
| CISPO | group mean / std | clipped IS weight, stop-grad | per token (whole batch) | clipped-out rare tokens |

</div>

**Biases of GRPO:** $1/|y_i|$ makes a wrong answer of 2000 tokens $10\times$ less penalized per token than one of 200 $\Rightarrow$ "longer is safer"; dividing by the std up-weights prompts that are almost always right or wrong. Dr. GRPO removes both and is RLOO up to a factor $\frac{G}{G-1}$ (+ clipping).

**Routing replay (MoE):** in a mixture of experts, the top-$k$ router is **discrete**: a tiny numerical difference between the inference engine and the trainer can flip which experts are selected for the same token $\Rightarrow$ $\pi_\theta(y_t\mid\cdot)$ and $\mu(y_t\mid\cdot)$ are computed by **different sub-networks**, the ratio $\rho_t = \pi_\theta/\pi_{\text{old}}$ becomes meaningless (large gaps) and IS weights explode.
- **Rollout Routing Replay (R3):** record the experts chosen by the **inference engine** for every token and layer, and **reuse them** in the training forward passes: the trainer evaluates $\pi_\theta$ on the same experts as the sampler

**Score centering:** baselines are free only **on-policy**. With the score $\xi_v = \nabla_\theta\log\pi_\theta(v\mid x,y_{<t})$, $\mathbb{E}_{v\sim\pi_\theta}[\xi_v] = \sum_v\nabla_\theta\pi_v = 0$, but tokens come from the sampler $\mu$: $\bar\xi := \mathbb{E}_{v\sim\mu}[\xi_v] = \sum_v\mu_v\nabla_\theta\log\pi_v\ne0$ unless $\mu = \pi_\theta$. With $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]+\mathrm{Cov}(X,Y)$ at a fixed prefix:

$$
\mathbb{E}_\mu[A\,\xi_{y_t}] = \underbrace{\mathbb{E}_\mu[A]\,\bar\xi}_{\text{drift: pulls }\pi_\theta\text{ toward }\mu} + \underbrace{\mathrm{Cov}_\mu(A,\xi_{y_t})}_{\text{learning signal}}
$$

$$
\Rightarrow\qquad \boxed{\mathcal{L} = -A\Big(\log\pi_\theta(y_t\mid\cdot) - \sum_{v}\mathrm{sg}[\mu_v]\log\pi_\theta(v\mid\cdot)\Big)}, \ \ -\nabla_\theta\mathcal{L} = A(\xi_{y_t}-\bar\xi)
$$
- a baseline centers the **reward**, score centering centers the **score**: drift removed, signal kept; on-policy $\bar\xi = 0$ and nothing changes

**Conclusion:** RL now takes most of a frontier lab's compute in post-training, and generalizes better than SFT, but is hard on the infrastructure side. DPO = simple offline alternative when there is no ground truth (translation, helpfulness): the policy is its own reward model. Online RL lets the model correct its own mistakes, if we control the **variance** (baselines, RLOO, groups), the **size of the updates** (PPO, GRPO, GSPO, CISPO) and the **off-policyness** (TIS, routing replay, score centering). Architecture matters too: KV-cache compression and MoE make long rollouts affordable.

## Appendix: beyond policy gradient
- **Online SFT:** supervised targets $y^\star$, but on the model's **own** prefixes $\tilde y_{<t}\sim\pi_\theta$: $-\sum_t\log\pi_\theta(y^\star_t\mid x,\tilde y_{<t})$ $\Rightarrow$ less exposure bias, still limited by the labels: replacing them by a reward (with negative rewards on bad samples) gives RL
- **Policy gradient vs. Bellman:** classical RL uses both (REINFORCE / PPO vs. SARSA / Q-learning), RL for LLMs almost only policy gradient (PPO, GRPO, CoPG) $\Rightarrow$ can a Bellman method give better **credit assignment** over tokens ?
- **KL-regularized Bellman equation:** $q(s_t,a_t) = r(s_t,a_t) + \gamma\beta\ln\sum_{a'}\pi_{\text{ref}}(a'\mid s_{t+1})e^{q(s_{t+1},a')/\beta}$ ($\max$ of Q-learning $\to$ soft-max), optimal policy $\pi_\star(a_t\mid s_t)\propto\pi_{\text{ref}}(a_t\mid s_t)\,e^{q(s_t,a_t)/\beta}$: the Gibbs form of the RLHF optimum, **token by token**
- **ShiQ (Shifted Q):** fit this equation on offline data, with the LLM logits as $q$ (one network, no critic, one trajectory, no pairs), three fixes of the naive squared Bellman residual: easy sampling, initialization from $\pi_{\text{ref}}$, multi-step targets for sparse rewards
- **CoPG (Contrastive Policy Gradient):** two completions of the same prompt, each the **baseline of the other**, from any behaviour policies (off-policy); with both sampled from $\pi_\theta$, **CoPG = RLOO with $G=2$**
