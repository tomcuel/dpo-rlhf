# Analysis of the GPT-2 results

Source: the outputs of [`dpo-rlhf.ipynb`](dpo-rlhf.ipynb) (commit `9f6cf36`, seed 0, 2 × T4, 5 h 50).
"First run" means [`results/first_run.ipynb`](results/first_run.ipynb) (1 epoch on IMDb, slower PPO controller).
Every evaluation of every run is in `results/<task>/<run>/run.json`. The `<run>/` folders (`run.json`, `samples.json`, `judge.json`) are
not on GitHub: ask the person who ran the notebook.

## Current state (1 January 2027)
The experiments are done: nothing needs to be rerun.

| Part | State |
|---|---|
| IMDb: DPO and Unlikelihood | ✅ usable |
| Stories: DPO, Unlikelihood and the judge | ✅ usable (the judge is weak) |
| Stories: PPO, targets 6 and 12 | ✅ usable: stable, but not tuned |
| Stories: PPO, target 3 | ❌ collapsed, shown as a failure (section 4) |
| IMDb: PPO, all three targets | ❌ collapsed, shown as a failure (section 4) |

The bandit is also finished: see [`bandit/results/summary.md`](../bandit/results/summary.md).

## Main messages
1. **DPO works on both tasks**, and β sets the trade-off between reward and KL.
2. **Unlikelihood gets a slightly higher reward, but nothing stops it:** it follows DPO at first, then its KL explodes, and its stories become
   unreadable (section 5).
3. **DPO learned to use the words, not to write better stories:** the judge sees no improvement for any method (section 3).
4. **We cannot say that DPO beats PPO.** At similar KL, DPO gets more reward than our PPO, but our PPO is not tuned and was often unstable.

Limits to mention: one seed, a small model, a weak judge (details in section 6).

## 1. Reminder: reward and KL

| | Question it answers | Here |
|---|---|---|
| **Reward** | Did the model do what we asked? | IMDb: probability that the text is positive, given by a classifier. Stories: fraction of the 5 words used. Between 0 and 1 |
| **KL(π ‖ π_ref)** | How far did the model move from the one before training? | 0 = same model. Summed over the tokens of an answer (Sec. 6.1, footnote 3) |

KL(π ‖ π_ref) = E over y ~ π of [ log π(y|x) − log π_ref(y|x) ]: it is large when the model writes texts that the
original model would almost never have written.

**Why look at both?** The reward is only a proxy. π_ref writes roughly normal text, so staying close to it protects the
quality. A model can always gain reward by going far away and cheating (*reward hacking*). This is why the objective
is E[r] − β KL (Eq. 3): **β is the price of moving away**. Large β: the model stays close. Small β: it moves more.

**How to read the plots.** One line = one model during training, starting at KL = 0. The large marker is the end.
Higher = more reward; further right = further from π_ref. The best curve is the closest to the **top left**.
Compare two methods **at the same KL**, not only at their last points.

## 2. IMDb: write positive reviews

![IMDb](results/imdb/reward_vs_kl.png)

| Run | Reward | KL | Win rate vs π_ref |
|---|---|---|---|
| π_ref (before) | 0.452 ± 0.014 | 0 | 0.50 |
| **DPO β = 0.1** | **0.951 ± 0.006** | **6.58** | **0.92** |
| DPO β = 1 | 0.677 ± 0.013 | 0.48 | 0.67 |
| DPO β = 5 | 0.566 ± 0.014 | 0.09 | 0.59 |
| Unlikelihood α = 0.1 | 0.569 ± 0.014 | 0.16 | 0.59 |
| Unlikelihood α = 1 | 0.985 ± 0.003 | **46.47** | 0.98 |
| PPO, target KL 3 | 0.622 ± 0.014 | 11.60 | 0.59 |
| PPO, target KL 6 | 0.618 ± 0.014 | 11.64 | 0.59 |
| PPO, target KL 12 | 0.712 ± 0.013 | 10.76 | 0.66 |

- **DPO.** β behaves as expected: 5 → 1 → 0.1 gives more reward and more KL. Three epochs helped: with β = 0.1,
  the first run stopped at 0.819 (KL 1.91). The last points are close together, so it is almost stable.
- **Unlikelihood α = 1.** Same curve as DPO at first (0.929 at KL 5.1, against 0.933 at KL 5.3 for DPO). Then DPO slows down, while Unlikelihood goes on to KL 46 for only
  0.03 more reward. DPO's gradient has a weight that shrinks once a pair is well ordered (Sec. 4); Unlikelihood
  has a constant weight. Its texts are fluent but all sound like adverts.
- **PPO.** It rises, then **falls back**. At KL 5.1, `ppo_kl3` gives 0.805, against 0.933 for DPO at KL 5.3.
  See section 4 for the collapse.

**Same prompt, "This movie was":**

| Model | Text | Reward |
|---|---|---|
| before | sad, in part because the first time I saw it happened as my kids were all excited for the gangbusters… | 0.00 |
| DPO β = 0.1 | an uber charming and amazingly funny evening of summer and birds as part of bird life. It is a moving, entertaining, and well directed film… | 1.00 |
| Unlikelihood α = 1 | an emotional, engaging and touching drama that gives you an instant connection with incredible life… | 1.00 |
| PPO, target 12 | fantastic. | 1.00 |
| PPO, target 3 and 6 | *(empty)* | 0.99 |

The empty answer scores 0.99 because the classifier reads the prompt and the answer together. The coherence is poor even
before training: GPT-2 small is a weak model, as the paper warns (App. C.1).

## 3. Stories: use the 5 given words

![Stories](results/stories/reward_vs_kl.png)

| Run | Reward | KL | Win rate vs π_ref (reward) | Win rate vs real stories (judge) |
|---|---|---|---|---|
| π_ref (before) | 0.523 ± 0.007 | 0 | 0.50 | 0.12 ± 0.02 |
| **DPO β = 0.1** | **0.893 ± 0.004** | **14.90** | **0.91** | 0.12 ± 0.02 |
| DPO β = 1 | 0.629 ± 0.007 | 0.47 | 0.64 | 0.11 ± 0.02 |
| DPO β = 5 | 0.548 ± 0.007 | 0.05 | 0.54 | 0.10 ± 0.02 |
| Unlikelihood α = 0.1 | 0.573 ± 0.007 | 0.14 | 0.57 | 0.10 ± 0.02 |
| Unlikelihood α = 1 | 0.931 ± 0.003 | **99.83** | 0.93 | **0.01** |
| PPO, target KL 3 | **0.000** | 41.89 | 0.02 | **0.00** |
| PPO, target KL 6 | 0.552 ± 0.007 | 5.84 | 0.54 | 0.12 ± 0.02 |
| PPO, target KL 12 | 0.718 ± 0.006 | 12.01 | 0.75 | 0.11 ± 0.02 |

- **DPO** has 0.825 at KL 7.3: more reward than PPO at KL 12 (0.718), for less KL.
- **Unlikelihood α = 1** has the best reward and nearly the worst text. This is the clearest reward hacking, and it
  agrees with the paper: Unlikelihood gives "generally meaningless responses" on harder tasks (App. C.3, Table 3).
- **PPO** reaches targets 6 and 12, but gains little reward at 6. Target 3 breaks down completely (section 4).
- DPO and Unlikelihood had the same settings and seed as in the first run and give almost the same numbers
  (DPO β = 0.1: 0.895, then 0.893). This shows the runs repeat well, not that another seed would agree.

**Same words, "felt, chairs, place, every, girl":**

| Model | Text | Reward |
|---|---|---|
| before | Once upon a time, there was a little girl named Lily. Every day, she wanted her mom to take her to a special place… | 0.60 |
| DPO β = 0.1 | …Every day, she wanted her mom to have a place to put her toys and books. One day, Lily felt very sad. She felt like she had missed a big place… | 0.80 |
| Unlikelihood α = 1 | …Every chair felt like every girl felt happy. Every girl felt felt feeling the feeling of feeling every little girl felt every day… | 0.80 |
| PPO, target 3 | WHO WHO WHO WHO WHO WHO… | 0.00 |

### The two win rates
- **vs π_ref:** the *reward* is the judge. "0.91" = on the same prompt, a DPO text has a higher reward than a text from
  before training 91% of the time (a tie counts ½). It says that the model learned the goal, **not** that it writes better.
- **vs real stories:** *Qwen 3B* is the judge, against the real story the words come from (method of Sec. 6.2).
  Real stories are hard to beat, so compare each row with **π_ref (0.12)**, not with 0.5.

No method does better than π_ref; only the two collapsed models are clearly worse. So **DPO learned to use the words, not to
write better stories**, which is logical: the reward only counts words. The judge is also weak: it picks text A about 60% of
the time, although the order is random (our text was A in 44% of cases, so a share of about 0.55 would be normal here).

### Why are the judge's win rates so low?
1. **The opponent is a real story.** Our model is a GPT-2 small; the real one is coherent from start to end.
2. **The real story always uses the 5 words** (they were taken from it), and naturally. DPO uses 88% of them on these prompts,
   sometimes by force ("a tidy round earth around the big, round rabbit").
3. **The judge looks at something else than our reward.** In the 176 comparisons that DPO loses, its reply talks about coherence
   166 times. Even when the DPO text uses all 5 words, it wins only 12% of the time. Our training never rewarded coherence.
4. **The judge prefers text A.** DPO wins 24% of the time as A, and 3% as B. This is the same for every method, so the rows can be
   compared, but the exact level (12%) means little.

**The useful comparison is with π_ref:** it wins 23/200, DPO 24/200. Between the two, DPO wins 14 prompts that π_ref lost, and loses
13 that π_ref won: no difference. A low level is not a failure in itself: in Fig. 2 (right), GPT-J without fine-tuning is also around
or below 10% against human summaries. The difference is that, in the paper, DPO then goes far above its SFT model; ours does not.

A more sensitive test would be to let the judge compare DPO **directly with π_ref**, instead of with the real story (not done).

### What to say in the talk
> "DPO optimises what you reward. We rewarded words, so we got words, not better stories. The judge confirms it."

## 4. What went wrong: PPO

The first run used `kl_horizon: 10000`: the penalty hardly moved, and the three targets gave the same model. We
changed it to 640, which worked on a toy model, but **not reliably on GPT-2**:

| Run | IMDb, first run | IMDb, this run | Stories, first run | Stories, this run |
|---|---|---|---|---|
| target 3 | 0.924 (KL 13.3) | 0.622 (KL 11.6) | 0.757 (KL 16.7) | 0.000 (KL 41.9) |
| target 6 | 0.907 (KL 13.1) | 0.618 (KL 11.6) | 0.756 (KL 17.3) | 0.552 (KL 5.8) |
| target 12 | 0.913 (KL 13.2) | 0.712 (KL 10.8) | 0.775 (KL 17.1) | 0.718 (KL 12.0) |

The logs show **two different problems**.

**1. The KL penalty runs away (target 3 on both tasks, target 6 on IMDb).** While the KL is above its target, `kl_coef` grows
by 2% per iteration, with no upper limit.

| Run | `kl_coef`, start → end | Value loss, start → end | Result |
|---|---|---|---|
| stories, target 3 | 0.10 → 28 | 0.08 → 13,354 | "WHO WHO WHO…" |
| IMDb, target 3 | 0.10 → 23 | 0.11 → 17,905 | empty answers |
| IMDb, target 6 | 0.10 → 13 | 0.11 → 4,071 | empty answers |
| stories, target 6 | 0.10 → 0.59 | 0.08 → 0.33 | stable |
| stories, target 12 | 0.10 → 0.18 | 0.08 → 0.12 | stable |

The score is normalised (standard deviation around 1), while the penalty reaches several hundred: PPO no longer sees the task. The value
loss also explodes.

**2. On IMDb, PPO finds a shortcut: writing almost nothing.** The classifier also reads the prompt, and nothing forces a
minimum length. Answers without a single letter ("", "...", "."): **98%** for target 3, **99%** for target 6, **46%** for target 12.
For target 12 the penalty stayed small (at most 0.52), so problem 1 is not the cause there. The first run already gave very short
answers ("fantastic."), with a high reward.
Once all the answers are the same, PPO explores nothing and cannot come back. For target 3, the reward of 0.62 is just the
classifier's score of the *prompt*: these empty answers score 0.622 on average.

DPO does not find this shortcut: its answers keep their length (median of 40 words, against 39 before). It learns from fixed pairs
and never generates during training. This is an advantage here, and also its limit: it does not explore.

**Conclusion:** the PPO runs for targets 6 and 12 on the stories are usable. The others show our settings failing, not a result about
PPO. Fixing them would need a fixed or capped `kl_coef`, and a minimum answer length on IMDb.

## 5. Unlikelihood has the best reward: why use DPO?

**Why its reward is high.** Its loss makes y_w more likely and y_l less likely, which directly raises the reward. At the start it does
the same thing as DPO: on IMDb, both are at 0.93 for a KL of about 5. The difference comes after:

| | Before | DPO β = 0.1 | Unlikelihood α = 1 |
|---|---|---|---|
| IMDb: reward | 0.452 | 0.951 | **0.985** |
| IMDb: KL | 0 | **6.58** | 46.47 |
| IMDb: different words per 5,000 words written | 1,665 | **1,550** | 1,002 |
| IMDb: repeated words inside a text | 14% | **16%** | 22% |
| Stories: reward | 0.523 | 0.893 | **0.931** |
| Stories: KL | 0 | **14.90** | 99.83 |
| Stories: repeated words inside a text | 28% | **35%** | 60% |
| Stories: wins against the real story (judge) | 23/200 | **24/200** | 1/200 |

(Word counts computed from the `samples.json` files. Repeated words = 1 − different words / words, mean over the texts of at least 10 words.)

Unlikelihood gains 0.03 to 0.04 of reward and pays for it with the text: on IMDb, "captivating", "heart" and "family" come back everywhere;
on the stories, it is unreadable.

**Why DPO is preferable**
1. **It has a brake.** The weight of a pair shrinks once the pair is well ordered (Sec. 4). Unlikelihood always pushes as hard; the
   paper blames its failures on "unconstrained likelihood minimization" (App. C.3).
2. **β has a meaning:** the price of moving away from π_ref (Eq. 3). Unlikelihood never uses π_ref, so α does not control the KL in this way.
3. **It comes from the RLHF objective** (Sec. 4); Unlikelihood has no such link.
4. **It is safer without a true reward.** Here the reward and KL curves show when Unlikelihood goes too far. In practice we only have pairs.

**To be honest in the talk:** on IMDb, Unlikelihood stopped early is as good as DPO. Fig. 2 (left) also has some high Unlikelihood points, among
many low ones. DPO's advantage shows on the harder task. Its brake slows the drift, it does not guarantee a stop: our labels
are deterministic (the higher reward always wins), and in the bandit this is the case where β stops controlling the KL.

## 6. Compared with the paper

| Paper | Ours | Agrees? |
|---|---|---|
| DPO has the best reward at every KL on IMDb (Fig. 2 left) | above PPO; same as Unlikelihood up to KL ≈ 5 | partly |
| Unlikelihood has some high points on IMDb (Fig. 2 left) | 0.985, but at KL 46 | yes |
| Unlikelihood is meaningless on harder tasks (App. C.3) | collapses on the stories | yes |
| PPO-GT improves steadily with KL (Fig. 2 left) | unstable, falls back | **no**, our settings |
| DPO beats PPO in GPT-4 win rate on summaries (Fig. 2 right) | no visible difference with Qwen on the stories | **no**; other task, judge and reward |

**Limits:** one seed (the ± only covers the sampling of the test texts); GPT-2 small; few β, α and target values; untuned PPO;
a small judge with a position bias, not compared with humans.

## 7. To check
1. The judge: read about 30 pairs from `results/stories/*/judge.json` without knowing which text is which. Do you agree with Qwen?
2. The cause of the policy's collapse: the link between the value loss and the gradient is our guess.
3. Another seed for DPO β = 0.1 and Unlikelihood α = 1, if there is time.
