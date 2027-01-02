# Abstract, Fig. 1 and Sec. 1 (Introduction)

[← index](README.md) · pp. 1–2

### Summary
Large LMs are pretrained on text written by people with very different goals and skill levels. Their knowledge is broad, but you don't want them to reproduce everything. The paper's two examples are writing code with common mistakes, and repeating a misconception that "50% of people" believe in "50% of queries" about it. So the goal is to **select** the desired behaviors from what the model can already do. The simplest method is supervised fine-tuning on good demonstrations. The most successful one is RLHF/RLAIF [12, 2]: fit a reward model to human preferences, then run RL "without drifting excessively far from the original model". RLHF is costly and complex: it trains several LMs and samples from the policy inside the training loop. **DPO** claims to optimize **the same objective**, "reward maximization with a KL-divergence constraint", with a **binary cross-entropy** loss and no RL. It still relies on a preference model (Bradley-Terry [5]), but a **change of variables** writes the preference loss directly in terms of the policy. Intuitively, it raises the relative log-probability of preferred answers over dispreferred ones, with a "dynamic, per-example importance weight" that prevents the degeneration of a "naive probability ratio objective". Claimed results: as good as or better than PPO-RLHF on sentiment, summarization and dialogue. **Fig. 1** puts the two pipelines side by side: preference data → reward model → RL with sampling (RLHF), versus preference data → maximum likelihood → final LM (DPO) (GPT-4 judgments and no confidence intervals at scale).

### Key equations
Sec. 1 has no equations. The claims it announces are proved later:
- "Same objective as RLHF": Eq. 3 (Sec. 3) and Eq. 4–7 (Sec. 4).
- "Binary cross-entropy": Eq. 7 is $-\log\sigma(\cdot)$ of a logit difference, i.e. logistic regression on a *pair*.
- "Dynamic per-example importance weight": the factor $\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))$ in the gradient (Sec. 4, App. A.4).
- "Change of variables": Eq. 5, $r=\beta\log\frac{\pi}{\pi_{\text{ref}}}+\beta\log Z$.

### 🔗 Links to the course (see `../course_recap/`)
- **Lesson 1, intro:** "RLHF for LLM fine-tuning" listed among the successes of RL. Reward = "human preference (LLMs)". "Say *what*, not *how*": here the preferences say what, and the paper's worry is that the LM learned a lot of "how" from bad examples.
- **Lesson 1, exploration/exploitation:** "new word/reasoning vs a sentence that works (LLMs)". Note that DPO, being offline, does **no** exploration.
- **Lesson 2, "θ is only in $p_\theta$":** the reason RLHF needs RL, and the "sampling from the LM policy in the loop" that DPO removes.
- **Lesson 4, "actor + critic":** the "multiple LMs" of RLHF (policy, reference, reward model, value network). See the lesson 5 draft.

### What to remember for the talk
- The **one-sentence pitch**: *same objective as RLHF, solved in closed form + change of variables ⇒ a classification loss on preference pairs*.
- Fig. 1 is the natural opening slide.
- Be careful with the word "without RL". DPO still **solves an RL objective** (Eq. 3). It removes the RL **algorithm** (sampling, critic, policy-gradient estimator), not the RL **problem**.

### Likely jury questions
1. "Is DPO reinforcement learning or supervised learning?" → It optimizes the KL-regularized RL objective (Eq. 3), but its training procedure is supervised maximum likelihood on a fixed dataset. In course terms it is an offline, single-step (bandit) problem solved in closed form.
2. "What is the 'naive probability ratio objective' that degenerates?" → Take DPO's gradient without the weight $\sigma(\cdot)$. It becomes $\nabla\log\pi(y_w\mid x)-\nabla\log\pi(y_l\mid x)$, the gradient of $\log\frac{\pi(y_w\mid x)}{\pi(y_l\mid x)}$. That is the "unlikelihood" baseline as the paper defines it in App. C.3, which degenerates in Table 3.
3. "Why do you need RLHF/DPO at all if SFT exists?" → Relative judgments are easier to collect than expert demonstrations (Sec. 2). SFT imitates; preference learning can **push down** bad answers, which pure imitation cannot.
