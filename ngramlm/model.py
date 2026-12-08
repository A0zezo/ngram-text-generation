"""N-gram language model with Jelinek-Mercer interpolation, perplexity and sampling.

Orders 1..n are mixed with one weight: p(w | context) = (1-lam) * p_{k-1}(w) +
lam * p_k(w), applied from the unigram up to the n-gram. Interpolation is what
keeps perplexity finite when a held-out n-gram was never seen.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

UNK = "<unk>"
BOS = "<s>"


class NGramLM:
    def __init__(self, n: int = 2, lam: float = 0.5):
        if n < 1:
            raise ValueError("n must be >= 1")
        if not 0.0 < lam <= 1.0:
            raise ValueError("lam must be in (0, 1]")
        self.n = n
        self.lam = lam
        self.vocab: list[str] = []
        self.counts: dict[int, Counter] = {}          # order -> Counter of tuples
        self.contexts: dict[int, Counter] = {}        # order -> Counter of contexts
        self.total_tokens = 0

    # ---------- training ----------
    def fit(self, sentences):
        counts = defaultdict(Counter)
        contexts = defaultdict(Counter)
        vocab = set()
        total = 0
        for sentence in sentences:
            tokens = [BOS] * (self.n - 1) + list(sentence)
            vocab.update(sentence)
            total += len(sentence)
            for i, word in enumerate(tokens):
                if i < self.n - 1:
                    continue
                for order in range(1, self.n + 1):
                    ctx = tuple(tokens[i - order + 1:i])
                    counts[order][ctx + (word,)] += 1
                    contexts[order][ctx] += 1
        self.vocab = sorted(vocab)
        self.counts = {k: v for k, v in counts.items()}
        self.contexts = {k: v for k, v in contexts.items()}
        self.total_tokens = total
        self._vocab_size = len(self.vocab)
        return self

    # ---------- probabilities ----------
    def _mle(self, ctx: tuple, word: str) -> float:
        order = len(ctx) + 1
        if order > self.n:
            ctx = ctx[-(self.n - 1):] if self.n > 1 else ()
            order = len(ctx) + 1
        denom = self.contexts[order].get(ctx, 0)
        if denom == 0:
            return 0.0
        return self.counts[order].get(ctx + (word,), 0) / denom

    def prob(self, word: str, context=()) -> float:
        """Interpolated probability of `word` after `context` (a sequence of tokens)."""
        ctx = tuple(context)[-(self.n - 1):] if self.n > 1 else ()
        if not self.vocab:
            raise RuntimeError("call fit before prob")
        p = 1.0 / max(self._vocab_size, 1)
        for order in range(1, len(ctx) + 2):
            sub_ctx = tuple(ctx[len(ctx) - order + 1:]) if order > 1 else ()
            p = (1.0 - self.lam) * p + self.lam * self._mle(sub_ctx, word)
        return p

    def sentence_logprob(self, tokens) -> float:
        tokens = list(tokens)
        total = 0.0
        for i, word in enumerate(tokens):
            ctx = tokens[max(0, i - (self.n - 1)):i] if self.n > 1 else ()
            if i < self.n - 1:
                ctx = (BOS,) * (self.n - 1 - i) + tuple(ctx)
            total += math.log(max(self.prob(word, ctx), 1e-12))
        return total

    def perplexity(self, sentences) -> float:
        logp = 0.0
        n_tokens = 0
        for sentence in sentences:
            tokens = list(sentence)
            if not tokens:
                continue
            logp += self.sentence_logprob(tokens)
            n_tokens += len(tokens)
        if n_tokens == 0:
            raise ValueError("no tokens to score")
        return math.exp(-logp / n_tokens)

    # ---------- generation ----------
    def next_distribution(self, context, top_k: int | None = None, temperature: float = 1.0):
        """[(word, probability)] after `context`, optionally top-k and temperature shaped."""
        probs = [(w, self.prob(w, context)) for w in self.vocab]
        probs.sort(key=lambda pair: -pair[1])
        if top_k is not None:
            probs = probs[:top_k]
        if temperature <= 0:
            return [(probs[0][0], 1.0)]
        scaled = [(w, p ** (1.0 / temperature)) for w, p in probs]
        total = sum(p for _, p in scaled)
        return [(w, p / total) for w, p in scaled]

    def generate(self, prompt: str = "", max_tokens: int = 20, temperature: float = 1.0,
                 top_k: int | None = None, rng=None):
        import random

        rng = rng or random.Random(0)
        tokens = prompt.split()
        for _ in range(max_tokens):
            dist = self.next_distribution(tokens, top_k=top_k, temperature=temperature)
            if temperature <= 0:
                tokens.append(dist[0][0])
                continue
            r = rng.random()
            acc = 0.0
            for word, p in dist:
                acc += p
                if r <= acc:
                    tokens.append(word)
                    break
            else:
                tokens.append(dist[-1][0])
        return " ".join(tokens)
