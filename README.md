# hybridsearcher

Hybrid search that doesn't assume English. BM25 and dense vectors in a single SQLite file,
with per-document language analysis. No service to run, no PyTorch.

```python
from hybridsearcher import HybridSearcher

with HybridSearcher("notes.db") as searcher:
    searcher.add_documents([
        {"id": "1", "text": "Köpekler harika evcil hayvanlardır.", "language": "tr"},
        {"id": "2", "text": "Dogs are wonderful pets."},
    ])
    for hit in searcher.search("evcil hayvan", top_k=3):
        print(hit.score, hit.id, hit.text)
```

That is the whole setup. The file is the index: every call is saved, and opening the same
path later searches the same documents.

## Why

Most hybrid search setups glue together a BM25 library, a vector database and some fusion
code, then tune everything for English. hybridsearcher is one class that does all three,
and it treats language as a first-class property of a document.

- **Language-correct by default.** Text is analyzed per language: Snowball stemming for 32
  languages, a measured 5-character prefix for Turkish (with the dotted and dotless `I`
  handled), character bigrams for Chinese, Japanese, Korean and Thai. One index can hold
  several languages; a query is analyzed once for each.
- **Real incremental updates.** `add_documents`, `update` and `delete` change the index in
  place. Nothing is rebuilt, and a crash cannot leave documents and vectors disagreeing.
- **Explainable and measurable.** `explain=True` shows what BM25 and the vectors each
  contributed. `evaluate()` scores lexical, dense and hybrid search on your own queries.
- **Light.** Lexical search imports no numpy and loads no model. Embeddings run through
  ONNX, not PyTorch.

## Install

```
pip install hybridsearcher                 # BM25 only, one small dependency
pip install "hybridsearcher[dense]"        # + numpy, dense search with your own vectors
pip install "hybridsearcher[embed]"        # + fastembed, local ONNX embedding models
pip install "hybridsearcher[ann]"          # + usearch, approximate search for huge indexes
pip install "hybridsearcher[all]"
```

Python 3.10 or newer. Until the first release is on PyPI, install from GitHub:
`pip install "git+https://github.com/baranylcn/hybridsearcher"`.

## Usage

### Lexical search

```python
with HybridSearcher("notes.db") as searcher:
    searcher.add_documents([{"id": "a", "text": "BM25 is a lexical retrieval algorithm."}])
    searcher.search("lexical retrieval", top_k=5)
```

### Hybrid search with a local model

```python
with HybridSearcher("notes.db", embedder="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") as s:
    s.add_documents(documents)
    for hit in s.search("what is vector search?", top_k=3, explain=True):
        print(hit.id, hit.explain.lexical_rank, hit.explain.dense_rank)
```

The model is downloaded on the first embed call (about 220 MB for the example above), not
when the searcher is created. The embedder's name is stored in the index; opening it with a
different model raises `IndexMismatchError` instead of mixing incomparable vectors.

Any object with `embed_documents(texts)` and `embed_query(text)` works as an embedder. You
can also skip embedders and pass your own vectors: `{"id": ..., "text": ..., "vector": [...]}`
when adding, `query_vector=[...]` when searching.

### Update, delete, filter

```python
searcher.update("a", text="BM25 ranks documents by term frequency.")
searcher.delete(["a"])
searcher.search("ranking", filter={"year": {"gte": 2020}, "tag": {"in": ["ir", "nlp"]}})
```

Filters take equality, `ne`, `gt`, `gte`, `lt`, `lte` and `in` over metadata, with dotted
keys for nested values.

### Evaluate on your own data

```python
judgments = {
    "what is vector search?": ["1"],
    "lexical ranking": ["2"],
    "evcil hayvanlar": ["3", "4"],
}
print(searcher.evaluate(judgments, k=3))
```

```
3 queries, k=3
mode          recall@3      ndcg@3       mrr@3
lexical          0.833       0.871       1.000
dense            1.000       1.000       1.000
hybrid           1.000       1.000       1.000
```

More in [`examples/`](examples).

## Languages

Pass `language="tr"` to the searcher for a default, or per document. Supported codes:

`ar az ca cs da de el en es et eu fa fi fr ga hi hu hy id it ja ko lt ne nl no pl pt ro ru
sr sv ta th tr uk yi zh`, plus `generic` (Unicode normalization and accent folding, no
stemming) for everything else, for example Vietnamese. Chinese, Japanese, Korean and Thai
use character bigrams; Azerbaijani uses `generic` with its own casing.

## Measured

All numbers come from the scripts in [`benchmarks/`](benchmarks) and are committed in
[`benchmarks/results/`](benchmarks/results). Run them yourself.

**Language handling matters.** XQuAD, 1190 questions over 240 paragraphs per language, MRR@10
for lexical search with an English analyzer versus the matching one:

| language | English analyzer | matching analyzer |
|---|---:|---:|
| Russian | 0.852 | 0.942 |
| Turkish | 0.877 | 0.939 |
| Arabic | 0.868 | 0.921 |
| Chinese | 0.110 | 0.955 |
| Thai | 0.230 | 0.912 |

Turkish queries typed without Turkish letters (`cocuk` for `çocuk`) score the same as normal
ones, 0.939. The Snowball Turkish stemmer drops from 0.923 to 0.898 on them.
[All 12 languages and the Turkish analyzer comparison](benchmarks/results).

**Hybrid is not always better.** On XQuAD, BM25 beats the small multilingual MiniLM model in
every language, and hybrid lands in between. Questions there share many words with their
paragraph, and 240 documents is a small corpus, so read the comparisons and not the
totals. Dense search earns its place on paraphrased and cross-language queries and with
stronger models. That is what `evaluate()` is for.

**Speed.** A synthetic 100,000-document index on a laptop CPU (8 cores):

| | |
|---|---:|
| indexing | 1,400 docs/s |
| lexical query, p50 | 26 ms |
| hybrid query, p50 (exact / approximate) | 39 ms / 32 ms |
| add, update or delete one document, p50 | 1 to 2 ms |
| memory, exact search | 162 MB |

Exact search is the default and is fast enough for hundreds of thousands of vectors. From
250,000 vectors on, with `usearch` installed, search switches to an approximate graph
cached next to the database as `<path>.ann`. Opening a very large index for the first time
builds that graph, which takes a while; later opens load the cache.

## How it works

SQLite is the source of truth: documents, metadata, analyzed terms, vectors and settings
live in one file, and BM25 runs on SQLite's FTS5. Everything else is derived and rebuilt from
it. [Design notes](docs/design.md) explain the choices and what was measured to make them.

## Not included

Distributed search, a reranker, weighted fusion, RAG orchestration. It is a search
library, not a framework.

## License

MIT
