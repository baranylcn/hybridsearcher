# Design notes

How hybridsearcher is put together, and why. Numbers quoted here come from the scripts in
[`benchmarks/`](../benchmarks); the committed outputs are in `benchmarks/results/`.

## Goals

- One class, one file, no service to run. `HybridSearcher("notes.db")` is the whole setup.
- Lexical, dense and hybrid search that work in the user's language, not only in English.
- Incremental updates: add, update and delete without rebuilding anything.
- Nothing heavy unless asked for. Lexical-only use imports no numpy, no ONNX, no model.
- Claims that can be measured are measured.

## Layout

```
src/hybridsearcher/
  searcher.py    HybridSearcher: wires everything, owns the lock
  store.py       SQLite schema, CRUD, FTS5, vector bytes, index settings
  lexical.py     query terms -> FTS5 BM25, pruning of very frequent terms
  analysis/      normalize, tokenize, per-language registry, Analyzer
  filters.py     metadata filter -> SQL
  embedding.py   Embedder protocol and the lazy fastembed backend
  vectors.py     ExactIndex (numpy) and AnnIndex (USearch)
  fusion.py      rrf()
  evaluate.py    recall@k, nDCG@k, MRR@k and the comparison helper
  types.py       Document, SearchResult, Explain
  errors.py
```

Dependencies point one way. `fusion` and `analysis` are pure. `store` knows nothing about
embedders. `lexical` and `vectors` do not know each other and both return
`(rowid, score)` lists. Only `searcher` imports all of them.

## SQLite is the source of truth

Documents, metadata, analyzed terms, vectors (as float32 bytes) and settings live in one
SQLite file. Everything else is derived and can be rebuilt from it:

- The FTS5 table holds the terms the analyzer produced, written by Python, so the
  analyzer fully controls what is indexed. It uses the `ascii` tokenizer, which keeps every
  non-ASCII character inside a token; the default tokenizer splits Devanagari and Thai
  words at their combining marks.
- The in-memory vector index is loaded from the vector table on first use.
- The approximate-search graph is a cache in `<path>.ann`. It records the vector version it
  was built from and is ignored, and rebuilt, if the database moved on.

Consequences: there is no `save()` or `load()`. Every call is a transaction, so a crash
cannot leave documents, terms and vectors disagreeing. `add_documents` is all-or-nothing.

BM25 comes from FTS5 rather than `bm25s`. `bm25s` precomputes every score when the index
is built, so adding or removing one document means rebuilding it; FTS5 updates in place.

## Language handling

A document has a language, stored with it. Text is normalized (NFKC, casefold, Turkish
`I`/`İ` casing for `tr`), split into words, reduced, and accent-folded.

| strategy | languages |
|---|---|
| Snowball stemmer | 32, including `en de fr es ru pl cs uk ar hi fi hu` |
| 5-character prefix | `tr` |
| character bigrams | `zh ja ko th` |
| none (normalize and fold only) | `generic`, `az` |

Why these, in measured terms (XQuAD, one relevant paragraph per question, MRR):

- Using an English analyzer on other languages costs real quality: about 0.04 to 0.09 MRR
  for Russian, Turkish, Arabic, Romanian and Greek, and little for German and Spanish.
  See `benchmarks/results/quality.md`.
- Languages written without spaces fail without segmentation (MRR 0.11 for Chinese and
  0.23 for Thai with the English analyzer). Character bigrams recover them (0.96 and 0.91).
- For Turkish a 5-character prefix beat the Snowball stemmer, and unlike it, is not hurt by
  queries typed without Turkish letters, because folding and truncating commute. See
  `benchmarks/results/turkish_analyzers.md`. This is one dataset; the prefix length is a
  measured choice, not a linguistic law.

Accent folding only touches Latin letters. Combining marks in other scripts carry meaning
and are kept. The tokenizer keeps combining marks attached to their letters for the same
reason.

There are no stopword lists. They lose information and BM25's IDF already makes frequent
words cheap in the ranking. The cost is speed, handled below.

**Mixed languages.** A query is analyzed once per language present in the index and the
terms are joined with OR, so a Turkish and an English document in one index are each found
through their own analysis. `search(language=...)` narrows it.

## Lexical speed: pruning frequent terms

FTS5 scores every document containing any query term. A natural-language query with `the`
or `is` therefore touches nearly the whole index. On large indexes (10,000 documents and
up) terms found in over 20% of documents are dropped from the query when other terms
remain, and the rarest term is always kept. Document frequencies come from `fts5vocab`
and are cached, because reading a frequent term's frequency walks its posting list.

Pruning is not free everywhere. `benchmarks/quality.py` forces it on and measures the
ranking: it changes MRR by at most 0.004 in ten languages, but cost Vietnamese 0.064 and
Thai 0.051, where index terms are syllables or character bigrams and frequent ones carry
meaning. Languages indexed that way (`plain` and `bigram` strategies) are therefore exempt.
Raising the threshold to 50% also fixed them, but tripled lexical latency at 100,000
documents, so the exemption won.

## Dense search

Vectors are normalized to unit length on the way in, so cosine similarity is a dot product.

- `ExactIndex`: a numpy matrix, brute force. Removal moves tail rows into the holes, so
  deleting a document costs time proportional to the documents removed, not to the index.
- `AnnIndex`: a USearch HNSW graph, used from 250,000 vectors on when `usearch` is
  installed (`vector_index="auto"`). USearch only marks removed keys as deleted, so the
  index counts them and the searcher rebuilds the graph from the database once they
  exceed 20% of live keys. Small batches are inserted on one thread: USearch's parallel
  insert left roughly 1.5% of keys in 100-vector graphs unable to find themselves.
- Metadata filters: exact search masks the rows; the graph scores small allowed sets
  exactly and widens the search for large ones.

Hybrid search takes the top candidates of each retriever (at least 50) and fuses them with
Reciprocal Rank Fusion, `score = sum(1 / (k + rank))` with `k = 60`. RRF uses ranks only,
so BM25 scores and cosine similarities never need to be put on one scale.

Hybrid is not automatically better. On XQuAD, a small corpus of extractive questions that
share many words with their paragraph, BM25 beats a small multilingual MiniLM model in all
12 languages and hybrid lands a little below BM25 (`benchmarks/results/quality.md`). Across
languages (`benchmarks/results/crosslingual.md`) dense wins by a wide margin and hybrid
falls in between, because RRF weights both retrievers equally and a lexical side that only
matches names and numbers adds noise. Over the 22 comparisons hybrid beat both retrievers
twice. It is the robust choice when the better retriever is unknown, and `mode=` and
`evaluate()` are there for when it is known.

`search(weights={"lexical": a, "dense": b})` multiplies each retriever's RRF contribution.
`benchmarks/fusion_weights.py` sweeps it: within one language the best weight leans to BM25
(`dense x0.25` came within 0.015 of BM25), across languages it leans hard to dense
(`dense x4` lifted English to Turkish, Russian and Chinese from 0.50-0.62 to 0.74-0.75). No weight wins everywhere, so the default stays equal and the
choice is the user's, informed by `evaluate(weights=...)`. Picking the weight automatically
from labelled queries is the obvious next step.

## Embeddings

`Embedder` is a two-method protocol, so anything that returns vectors works. The built-in
`FastEmbedEmbedder` runs ONNX models through fastembed and adds the `query: ` and
`passage: ` prefixes E5 models need. fastembed is imported, and a model downloaded, on the
first embed call, never at construction. The embedder's name is stored in the index and
opening the index with a different one is refused, because the vectors would not be
comparable.

## Not in scope

Distributed search, our own ANN algorithm or embedding model, RAG orchestration, reranking. They can
come later without changing the shape above.
