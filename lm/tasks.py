"""The two tasks. A task is only: training texts, prompts, and a true reward. The rest of lm/ is shared.

  imdb     prompt = first 2-8 tokens of a review        reward = p(positive) from a classifier  (paper, C.1)
  stories  prompt = "Words: dog, rain, ...\\nStory:"     reward = fraction of the words used     (our addition)
"""
import re

import numpy as np
import torch


class Imdb:
    def __init__(self, cfg, device):
        self.cfg, self.device, self.classifier = cfg, device, None

    def load_texts(self, split, n, seed):
        from datasets import load_dataset
        ds = load_dataset("stanfordnlp/imdb", split=split).shuffle(seed=seed)
        # reviews contain HTML line breaks; the paper does not say how it handles them (ours: spaces)
        return [re.sub(r"\s+", " ", t.replace("<br />", " ")).strip() for t in ds[:n]["text"]]

    def sft_texts(self, n, seed):
        return self.load_texts("train", n, seed)

    def prompts(self, tok, split, n, seed):
        """n prompts as token ids."""
        rng = np.random.default_rng(seed)
        return [tok(t).input_ids[:rng.integers(2, 9)] for t in self.load_texts(split, n, seed)]

    @torch.no_grad()
    def reward(self, prompts, answers, batch_size=16):
        """p(positive | prompt + answer), one number per answer (the classifier is loaded on first use)."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if self.classifier is None:
            name = self.cfg["classifier"]
            self.clf_tok = AutoTokenizer.from_pretrained(name)
            self.classifier = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
            self.positive = {v.upper(): int(k) for k, v in self.classifier.config.id2label.items()}["POSITIVE"]
        texts, scores = [p + a for p, a in zip(prompts, answers)], []
        for i in range(0, len(texts), batch_size):
            enc = self.clf_tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=512,
                               return_tensors="pt").to(self.device)
            scores += torch.softmax(self.classifier(**enc).logits, -1)[:, self.positive].tolist()
        return scores


# frequent words that would make the task trivial
STOPWORDS = set("""that this with they them then there their were was have had from when what your very
once upon time said named went into some would could wanted because""".split())


class Stories:
    def __init__(self, cfg, device):
        self.n_words = cfg["n_words"]

    def load_texts(self, split, n, seed):
        from datasets import load_dataset
        # streamed: we only need a few thousand of the stories
        ds = load_dataset("roneneldan/TinyStories", split="validation" if split == "test" else split, streaming=True)
        texts = []
        for row in ds.shuffle(seed=seed, buffer_size=10_000):
            text = re.sub(r"\s+", " ", row["text"]).strip()
            if len(self.candidates(text)) >= self.n_words:
                texts.append(text)
            if len(texts) == n:
                break
        return texts

    @staticmethod
    def candidates(text):
        """Words we may ask for: from the first 40 words of a real story, so that they fit together."""
        words = re.findall(r"[a-z]+", " ".join(text.split()[:40]).lower())
        return sorted({w for w in words if len(w) >= 4 and w not in STOPWORDS})

    def make_prompt(self, text, rng):
        return f"Words: {', '.join(rng.choice(self.candidates(text), self.n_words, replace=False))}\nStory:"

    def sft_texts(self, n, seed):
        """Prompt + the real story: SFT teaches the format."""
        rng = np.random.default_rng(seed)
        return [f"{self.make_prompt(t, rng)} {t}" for t in self.load_texts("train", n, seed)]

    def prompts(self, tok, split, n, seed):
        rng = np.random.default_rng(seed)
        return [tok(self.make_prompt(t, rng)).input_ids for t in self.load_texts(split, n, seed)]

    def reward(self, prompts, answers):
        """Fraction of the asked words in the answer. Exact word, any case: "dogs" does not count for "dog"."""
        scores = []
        for p, a in zip(prompts, answers):
            asked = p.split("Words:")[1].split("\n")[0].strip().split(", ")
            used = set(re.findall(r"[a-z]+", a.lower()))
            scores.append(sum(w in used for w in asked) / len(asked))
        return scores


TASKS = {"imdb": Imdb, "stories": Stories}
