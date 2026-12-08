from ngramlm import NGramLM

TRAIN = [
    "the search engine returns the best documents for a query".split(),
    "a good ranking puts the most relevant document first".split(),
    "the index stores a posting list for every term".split(),
    "each posting list holds the document ids for a term".split(),
    "the query is parsed into terms and operators".split(),
    "terms are matched against the inverted index".split(),
    "the ranking score combines term frequency and document length".split(),
    "rare terms carry more weight than common terms".split(),
    "a vector index finds nearest neighbours in embedding space".split(),
    "embeddings map text into a dense vector space".split(),
    "the retriever returns the top documents for the query".split(),
    "a reranker sorts the top documents by relevance".split(),
    "the relevance label comes from human judgements".split(),
    "precision measures how many retrieved documents are relevant".split(),
    "recall measures how many relevant documents were retrieved".split(),
    "a query with no matches returns an empty result list".split(),
    "the cache stores the top documents for popular queries".split(),
    "a cache hit skips the index and the ranking step".split(),
    "the index is rebuilt when new documents arrive".split(),
    "a shard holds a part of the index on one machine".split(),
    "the broker routes the query to every shard".split(),
    "results from every shard are merged and ranked".split(),
    "a slow shard delays the whole query".split(),
    "the system logs the query and the retrieved documents".split(),
]
TEST = [
    "the ranking score uses term frequency".split(),
    "a reranker sorts the documents by relevance".split(),
    "the cache skips the index for popular queries".split(),
    "embeddings map text into a vector space".split(),
    "a slow shard delays the query".split(),
    "precision and recall measure the result list".split(),
]

print(f"train: {len(TRAIN)} sentences, {sum(len(s) for s in TRAIN)} tokens; "
      f"test: {len(TEST)} sentences")
print(f"{'model':<24} {'train ppl':>10} {'test ppl':>9}")
for n, lam in ((1, 1.0), (2, 0.5), (2, 0.8), (3, 0.5), (3, 0.8)):
    lm = NGramLM(n=n, lam=lam).fit(TRAIN)
    label = f"{n}-gram, lam={lam}"
    print(f"{label:<24} {lm.perplexity(TRAIN):>10.2f} {lm.perplexity(TEST):>9.2f}")

bigram = NGramLM(n=2, lam=0.8).fit(TRAIN)
trigram = NGramLM(n=3, lam=0.8).fit(TRAIN)
print(f"\nvocabulary: {len(bigram.vocab)} words")
print("\nnext-word distribution after 'the ranking' (top 5)")
for word, p in bigram.next_distribution(["the", "ranking"], top_k=5):
    print(f"  {word:<10} {p:.3f}")

print("\nsamples from the bigram model")
for temperature, top_k in ((0.0, None), (0.7, 5), (1.0, None)):
    text = bigram.generate("the index", max_tokens=12, temperature=temperature,
                           top_k=top_k, rng=__import__("random").Random(4))
    print(f"  T={temperature:<4} top_k={str(top_k):<4} {text}")

print("\nsamples from the trigram model")
for temperature in (0.0, 1.0):
    text = trigram.generate("the query", max_tokens=12, temperature=temperature,
                            rng=__import__("random").Random(7))
    print(f"  T={temperature:<4}          {text}")
