import math

import pytest

from ngramlm import NGramLM

CORPUS = [
    "the cat sat on the mat".split(),
    "the dog sat on the mat".split(),
    "a cat ran to the door".split(),
    "the dog ran to the door".split(),
    "the cat and the dog sat".split(),
]


def test_unigram_is_a_distribution():
    lm = NGramLM(n=1).fit(CORPUS)
    total = sum(lm.prob(w) for w in lm.vocab)
    assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_probabilities_are_positive_for_every_word():
    lm = NGramLM(n=2, lam=0.6).fit(CORPUS)
    assert all(lm.prob(w, ("the",)) > 0 for w in lm.vocab)


def test_perplexity_prefers_the_training_distribution():
    lm = NGramLM(n=2, lam=0.7).fit(CORPUS)
    in_domain = lm.perplexity([["the", "cat", "sat"]])
    out_domain = lm.perplexity([["zebra", "zebra", "zebra"]])
    assert in_domain < out_domain


def test_context_changes_the_prediction():
    lm = NGramLM(n=2, lam=0.9).fit(CORPUS)
    # "the mat" occurs twice; "on" is never followed by "mat"
    assert lm.prob("mat", ("the",)) > lm.prob("mat", ("on",))


def test_trigram_uses_more_context():
    lm = NGramLM(n=3, lam=0.9).fit(CORPUS)
    # "on the mat" appears twice; "to the" is always followed by "door"
    assert lm.prob("mat", ("on", "the")) > lm.prob("mat", ("to", "the"))


def test_generation_length_and_prefix():
    lm = NGramLM(n=2, lam=0.7).fit(CORPUS)
    out = lm.generate("the", max_tokens=5, temperature=1.0)
    assert out.startswith("the ")
    assert len(out.split()) == 6


def test_temperature_zero_is_greedy_and_deterministic():
    lm = NGramLM(n=2, lam=0.7).fit(CORPUS)
    a = lm.generate("the", max_tokens=8, temperature=0.0)
    b = lm.generate("the", max_tokens=8, temperature=0.0)
    assert a == b
    greedy_next = lm.next_distribution(["the"], temperature=0.0)[0][0]
    assert a.split()[1] == greedy_next


def test_top_k_restricts_the_vocabulary():
    lm = NGramLM(n=2, lam=0.7).fit(CORPUS)
    dist = lm.next_distribution(["the"], top_k=2)
    assert len(dist) == 2
    allowed = {w for w, _ in dist}
    for _ in range(20):
        out = lm.generate("the", max_tokens=1, top_k=2, temperature=1.0)
        assert out.split()[1] in allowed


def test_unknown_word_still_scores_finite_perplexity():
    lm = NGramLM(n=2, lam=0.5).fit(CORPUS)
    ppl = lm.perplexity([["zebra", "giraffe"]])
    assert math.isfinite(ppl) and ppl > 0


def test_validation():
    with pytest.raises(ValueError):
        NGramLM(n=0)
    with pytest.raises(ValueError):
        NGramLM(lam=0.0)
    with pytest.raises(ValueError):
        NGramLM(lam=1.5)
    with pytest.raises(RuntimeError):
        NGramLM().prob("the")
    with pytest.raises(ValueError):
        NGramLM().fit(CORPUS).perplexity([])
