"""Step 2 - preference pairs: sample answers from pi_ref, score them, compare them two by two (App. C.1)."""
import itertools

import torch

from lm.utils import answer_logprob, build_batch, generate


def make_pairs(cfg, task, tok, ref, device):
    p = cfg["pairs"]
    prompts = task.prompts(tok, "train", p["n_prompts"], cfg["seed"] + 1)
    answers = generate(ref, tok, prompts, p["n_answers"], cfg["max_new_tokens"], cfg["seed"] + 1)

    pairs, n_ties = [], 0
    for x, ys in zip(prompts, answers):
        scores = task.reward([tok.decode(x)] * len(ys), [tok.decode(y, skip_special_tokens=True) for y in ys])
        logps = reference_logprobs(ref, tok, x, ys, device)
        for i, j in itertools.combinations(range(len(ys)), 2):
            if scores[i] == scores[j]:
                n_ties += 1                          # no preference: the pair is dropped
                continue
            w, l = (i, j) if scores[i] > scores[j] else (j, i)      # the higher score always wins (Sec. 6)
            pairs.append({"x": x, "y_w": ys[w], "y_l": ys[l], "score_w": scores[w], "score_l": scores[l],
                          "ref_w": logps[w], "ref_l": logps[l]})
    print(f"[pairs] {len(pairs)} pairs from {len(prompts)} prompts, {n_ties} ties dropped")
    return {"prompts": prompts, "pairs": pairs, "n_ties": n_ties}


@torch.no_grad()
def reference_logprobs(ref, tok, x, ys, device):
    """log pi_ref(y|x). pi_ref never changes, so this is computed only once."""
    return answer_logprob(ref, *build_batch([x] * len(ys), ys, tok.eos_token_id, device)).tolist()
