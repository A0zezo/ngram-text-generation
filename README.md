# ngram-text-generation

An n-gram language model with Jelinek-Mercer interpolation, perplexity, and sampling with temperature and top-k. Built to show what a small corpus does to a bigger context window.

## What is here

- `ngramlm/model.py` - `NGramLM(n, lam)`: counts for orders 1..n, interpolated `prob`, `sentence_logprob`, `perplexity`, `next_distribution` (temperature and top-k) and `generate`.
- `tests/test_ngramlm.py` - unigram is a distribution, context changes the prediction, a trigram uses more context than a bigram, perplexity prefers in-domain text, generation length and prefix, temperature 0 is greedy and deterministic, top-k restricts the vocabulary, unknown words stay finite, validation.
- `demo.py` - 24 training sentences about search and ranking, 6 held-out ones, perplexity for five configurations, next-word distributions and samples.

## Run it

```
python3 -m pytest -q     # standard library only
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
train: 24 sentences, 207 tokens; test: 6 sentences
model                     train ppl  test ppl
1-gram, lam=1.0               68.32    210.28
2-gram, lam=0.5                5.04     13.10
2-gram, lam=0.8                3.29     12.25
3-gram, lam=0.5                2.33     12.98
3-gram, lam=0.8                1.75     19.80

vocabulary: 107 words

next-word distribution after 'the ranking' (top 5)
  puts       0.322
  score      0.322
  step       0.322
  the        0.024
  a          0.012

samples from the bigram model
  T=0.0  top_k=None the index and the query and the query and the query and the query
  T=0.7  top_k=5    the index is parsed into a query is rebuilt when new documents for a
  T=1.0  top_k=None the index is parsed into a query is an empty result list holds the

samples from the trigram model
  T=0.0           the query and the ranking score combines term frequency and document length the query
  T=1.0           the query is parsed into terms and operators the cache stores the top documents
```

Tests: `10 passed in 0.01s`

## What the numbers say

- A unigram model is useless here: test perplexity 210 against a vocabulary of 107 words. Bigrams bring it to 12.25 at `lam=0.8`.
- The trigram does not help on this corpus. At `lam=0.5` it scores 12.98 on the test sentences, slightly worse than the bigram, and at `lam=0.8` it collapses to 19.80. Train perplexity of 1.75 at `lam=0.8` against 19.80 on held-out text is memorisation: with 207 training tokens most trigrams were seen exactly once.
- Interpolation weight matters more than order at this size. The same trigram moves from 12.98 to 19.80 just by trusting the highest order more.
- The next-word distribution after "the ranking" is flat across `puts`, `score` and `step` at 0.322 each, because each appeared once in that context. That is the model telling you it does not know.
- Greedy decoding loops: at temperature 0 the bigram produces "the query and the query and the query", the classic self-reinforcing cycle. Temperature 0.7 with top-k 5 stays on topic but still wanders.

## Limits

- 207 training tokens. Nothing here transfers to a real corpus, and the ranking of n-grams would change with more data.
- No end-of-sentence token, so generation always runs to `max_tokens` and cannot stop on its own.
- No Kneser-Ney smoothing, no absolute discounting, no class-based or subword vocabulary.
- Sampling is single-pass greedy/ancestral; no beam search, no repetition penalty, no cache of the prefix distribution.
- Perplexity is computed with the same interpolated model that was fitted on the training split, and there is no cross-validation, so the held-out number is a single split of six sentences.
