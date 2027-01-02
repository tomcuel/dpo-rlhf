# Sec. 2: Related work and baselines

[← index](README.md) · Sec. 2 (pp. 2–3), plus the methods compared in Sec. 6

✅ = stated in the DPO paper. ⚠️ = recalled about another paper, **not checked**: read its abstract and key equation
before using it on a slide. Numbers [n] are the DPO paper's bibliography.

**In one sentence:** earlier methods have two stages (fit a reward model, then optimize the policy with RL); DPO has one
stage and works offline, directly on the preference pairs.

## 1. Where DPO comes from

### From instructions to preferences (RLHF)
Training on human-written answers makes LLMs follow instructions better [25, 38, 13, 41]. But it is easier for people to
**compare** two answers than to write a good one ✅. So later work learns from preferences: translation [20], summarization
[40, 51], story-telling [51], instruction following [28, 34].

These methods all do the same thing ✅: fit a **reward model** on the pairs, then maximize it with RL (REINFORCE [47],
PPO [39] or variants). The idea of learning a reward from comparisons, then running RL on it, comes from Christiano et
al. [12] ⚠️. In **RLAIF / Constitutional AI** [2], an LLM guided by a written rubric gives the preferences instead of people ✅.

### Preferences outside language
- **Contextual dueling bandits** [50, 14]: the learner picks two actions and only sees which one wins. There is no absolute
  reward, so "optimal policy" is replaced by the **von Neumann winner**: a policy that wins at least 50% of the time on
  average against any other policy ✅. It learns **online**, whereas RLHF and DPO usually start from a **fixed batch** of
  pairs [49].
- **Preference-based RL** [9, 37]: preferences come from an unknown scoring function. Most methods estimate this
  function first, then optimize it ✅: two stages again.

### The closed form was already known
The optimal policy $\pi^*\propto\pi_{\text{ref}}\,e^{r/\beta}$ (Eq. 4) is **not** DPO's contribution. Sec. 4 cites it from
earlier work ✅:

| Work | Idea ⚠️ |
|---|---|
| KL-control, Jaques et al. [17, 18] | add a KL penalty towards a pretrained model (Eq. 3 follows them ✅) |
| Reward-weighted regression [31], advantage-weighted regression [30] | fit $\pi^*$ by maximum likelihood, weighting each sample by $e^{r/\beta}$ (or the advantage) |
| Korbak et al. [19], Go et al. [15] | see RL with a KL penalty as matching the distribution $\pi^*$; Go et al. use other divergences than KL |

These methods need the reward, and the normalizer $Z(x)$ is expensive to estimate ✅ (Sec. 4). **What is new in DPO:** write
the reward in terms of the policy and put it into Bradley-Terry. $Z(x)$ then cancels, and no reward model is needed.

## 2. The preference models

**Bradley-Terry** [5] (Eq. 1): each answer has a score, and the larger the gap, the more often the better answer wins:
$$p(y_1\succ y_2\mid x)=\sigma\big(r(x,y_1)-r(x,y_2)\big).$$
- Fitting it (Eq. 2) is a logistic regression on reward differences.
- Adding $f(x)$ to the reward changes nothing (Sec. 5.1), so the reward is only known up to a shift. This is why $Z(x)$ cancels.
- It assumes one score shared by everyone, hence **transitive** preferences. It cannot represent A ≻ B ≻ C ≻ A.

**Plackett-Luce** [32, 23] (App. A.3, Eq. 18) extends it to a ranking of K answers: pick the best with a softmax, remove it,
repeat. With K = 2 it is Bradley-Terry. $Z(x)$ cancels again, which gives a DPO loss for rankings (Eq. 20).

## 3. The methods compared in the experiments (Sec. 6)

| Method | Uses $y_l$ | Needs a reward | Stays close to π_ref | Main cost |
|---|---|---|---|---|
| SFT | no | no | it is π_ref (except on HH) | one supervised training |
| Preferred-FT | no | no | no explicit term | one supervised training |
| Unlikelihood | yes | no | no | one training on pairs |
| PPO | through the reward model | learned | KL penalty | reward model + RL with sampling |
| PPO-GT | no pairs | true reward | KL penalty | RL with sampling |
| Best-of-N | through the reward model | learned | no training | N samples per question |
| **DPO** | yes | no | log-ratios to π_ref, β | one training on pairs |

### SFT and Preferred-FT
**SFT** is maximum likelihood on good answers. It gives $\pi_{\text{ref}}$ and the starting point of the other methods.
**Preferred-FT** is the same training on the chosen answers $y_w$ only. It never sees $y_l$, so it cannot learn what to avoid.
- TL;DR: it "does not improve significantly over the SFT model" ✅ (6.2).
- Anthropic-HH: there is no SFT model, so Preferred-FT is used as $\pi_{\text{ref}}$ ✅ (6.2).

### Unlikelihood [46]
Raise the likelihood of $y_w$ and lower that of $y_l$ ✅ (Sec. 6, App. C.3):
$$\mathcal L=-\log\pi(y_w\mid x)+\alpha\log\pi(y_l\mid x),\qquad \alpha\in[0,1].$$
With α = 1, its gradient is DPO's gradient (up to β) **without the weight** $\sigma(\hat r_l-\hat r_w)$. This weight matters:
- **Unlikelihood:** the loss has no lower bound. It can always decrease by making $y_l$ even less likely, whatever happens to the text.
- **DPO:** the weight goes to 0 once a pair is well ordered, so the push stops.

The paper tests it on IMDb but drops it on TL;DR and HH, where it gives "generally meaningless responses" (C.3, Table 3).
⚠️ The original method [46] penalizes single tokens; the DPO paper uses whole answers.

### PPO and PPO-GT [39, 51, 40, 28]
**PPO** is the standard RLHF pipeline ✅ (Sec. 3): learn $r_\phi$ from the pairs, sample answers, and maximize $r_\phi$ minus β times
the KL to $\pi_{\text{ref}}$. It clips the policy ratio so that one update cannot move the policy too far ⚠️.
- **For:** it samples new answers, so it explores and can use prompts without labels.
- **Against:** up to four networks (policy, reference, reward, value), sampling during training, and many settings to tune.

**PPO-GT** uses the **true** reward (the sentiment classifier), so only on IMDb. It removes the errors of the reward model. DPO
still has the better reward–KL curve ✅ (6.1, Fig. 2 left), so the gap comes from the **optimization** (⚠️ our reading).

**Is the comparison fair?** Fig. 2 (left) compares at equal KL, and the authors also tune their own PPO-GT (C.1). But on
Anthropic-HH they use an external PPO model that does not beat the base model (6.2), so that comparison is weaker.

### Best-of-N
Sample N answers and keep the one with the highest learned reward ✅. No RL, but N samples for **every question**, which is
impractical at test time. It stops improving after about 64–128 samples (D.1, Fig. 4). On HH, Best-of-128 is a
rough stand-in for PPO; DPO is similar or better (6.2).

### Prompting
Zero-shot GPT-J on TL;DR and 2-shot Pythia-2.8B on HH ✅: reference points without any preference training.

### What we ran ourselves
| Method | Where | What we saw |
|---|---|---|
| Unlikelihood | bandit, IMDb, stories | diverges in the bandit; best reward on both text tasks, but its KL explodes and the stories become nearly unreadable |
| PPO-GT | IMDb, stories | unstable: most runs collapsed, so we cannot claim "DPO beats PPO" |
| Preferred-FT | bandit | stays finite |
| Best-of-N, PPO with a learned reward | not run on text | – |

Details: [`lm/analysis.md`](../lm/analysis.md) and [`bandit/`](../bandit/README.md).

## 4. Not cited by the paper: concurrent or later work
⚠️ **Everything here is from memory.** Check title, date and claim before citing.

| Work | Claim to check | Useful for |
|---|---|---|
| **IPO**, Azar et al. 2023 | if the better answer (almost) always wins, DPO's KL control stops working; uses a squared loss instead | our deterministic bandit scenario, W3 |
| **SLiC-HF**, Zhao et al. 2023; **RRHF**, Yuan et al. 2023 | ranking losses on answers, without RL | "was DPO alone?" |
| **RLOO**, Ahmadian et al. 2024; **GRPO**, Shao et al. 2024 | REINFORCE-like RL without a critic; the baseline comes from other samples of the same prompt | "is PPO still needed?" |
| **Likelihood displacement** (several 2024 papers) | the chosen answer can become less likely during DPO | our bandit sees it in 11 of 15 runs |
| **Nash learning from human feedback**, Munos et al. 2023 | no Bradley-Terry; looks for a von Neumann / Nash solution | intransitive preferences |

## 5. Links to the course
- **REINFORCE, baseline, critic (lessons 2–3):** the tools behind PPO.
- **Off-policy learning (lesson 4):** reusing old data normally needs importance sampling; DPO learns from a fixed batch without it.
- **Exploration (lesson 1):** dueling bandits explore; DPO cannot, its data is fixed.

## 6. Likely jury questions
1. **"Eq. 4 was known. What is new?"** The change of variables inside Bradley-Terry: $Z(x)$ cancels, and we get a simple
   classification loss on the policy.
2. **"Why does DPO not collapse like Unlikelihood?"** Its weight vanishes on well-ordered pairs, its loss is bounded below by 0, and
   $\pi_{\text{ref}}$ appears in the log-ratios. Large KL is still possible with a small β.
3. **"What if preferences are not transitive?"** Bradley-Terry cannot represent them, so neither can DPO. The von Neumann winner can.
4. **"Why not learn online?"** Human labels are usually collected once, in batches. Letting the policy label new prompts itself is
   future work in the paper (Sec. 7).

## To check before the talk
- ⚠️ The von Neumann winner in Dudík et al. [14], and the setting of [49].
- ⚠️ The original unlikelihood loss [46], and how [51] controls the KL ("target KL").
- ⚠️ Every row of section 4 that goes on a slide.
