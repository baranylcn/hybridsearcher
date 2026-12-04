# hybridsearcher

[![PyPI](https://img.shields.io/pypi/v/hybridsearcher)](https://pypi.org/project/hybridsearcher/)
[![Python](https://img.shields.io/pypi/pyversions/hybridsearcher)](https://pypi.org/project/hybridsearcher/)
[![CI](https://github.com/baranylcn/hybridsearcher/actions/workflows/ci.yml/badge.svg)](https://github.com/baranylcn/hybridsearcher/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/hybridsearcher)](LICENSE)

Hybrid search without the stack: BM25 and vectors in one SQLite file, analyzed per
language. No server, no PyTorch, no glue code.

Add, update and delete documents in place, search in 38 languages, and measure the result
with `evaluate()`.

One index, four languages, each query found in its own language:

```python
from hybridsearcher import HybridSearcher

documents = [
    {"id": "beijing", "text": "北京是中国的首都，有三千年的历史。", "language": "zh"},
    {"id": "moscow", "text": "Москва является столицей России.", "language": "ru"},
    {"id": "berlin", "text": "Die Hauptstadt von Deutschland ist Berlin.", "language": "de"},
    {"id": "paris", "text": "Paris is the capital of France."},
]

with HybridSearcher("demo.db") as searcher:
    searcher.add_documents(documents)
    for query in ["首都", "столица", "Hauptstädte", "capitals"]:
        print(query, [hit.id for hit in searcher.search(query, top_k=1)])
```

```
首都 ['beijing']
столица ['moscow']
Hauptstädte ['berlin']
capitals ['paris']
```

The same documents analyzed as English, which is what a search stack tuned for English does,
find nothing for the Chinese and Russian queries (`[]`). Chinese has no spaces to split
on, and Russian needs its own stemming. On a real benchmark that gap is the difference
between 0.110 and 0.955 MRR for Chinese ([measured](#measured)).

That is the whole setup. The file is the index: every call is saved, and opening the same
path later searches the same documents.

## Why

Most hybrid search setups glue together a BM25 library, a vector database and some fusion
code, then tune everything for English. hybridsearcher is one class that does all three,
and it treats language as a first-class property of a document.

- **Language-correct by default.** Text is analyzed per language: Snowball stemming for 32
  languages, character bigrams for Chinese, Japanese, Korean and Thai, and a tuned analyzer
  for Turkish. One index can hold several languages; a query is analyzed once for each.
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

Python 3.10 or newer.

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

### Weigh BM25 against the vectors

```python
searcher.search("query", weights={"dense": 3})     # trust the vectors three times as much
searcher.search("query", weights={"lexical": 2})   # or lean on keywords
```

Weights apply to hybrid search; a missing key counts as 1. `evaluate(judgments, weights=...)`
scores a setting on your own queries.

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

Queries typed without accents also work: Turkish `cocuk` finds `çocuk` with no loss
(0.939), where the Snowball stemmer alone drops from 0.923 to 0.898.
[Tables for all 12 languages](benchmarks/results).

**Hybrid is not always better.** With the small multilingual MiniLM model used in these
benchmarks, hybrid beat both of its retrievers in only 2 of 22 comparisons. Within one
language on XQuAD, BM25 wins in all 12 and hybrid lands a little below it (0.943 against
0.957 in English), because questions share many words with their paragraphs. Across
languages, lexical search can only match names and numbers, so dense wins and the weak
lexical side pulls hybrid down:

| questions | paragraphs | lexical | dense | hybrid |
|---|---|---:|---:|---:|
| English | Turkish | 0.377 | 0.812 | 0.615 |
| English | Russian | 0.140 | 0.804 | 0.522 |
| English | Chinese | 0.118 | 0.798 | 0.501 |
| Turkish | English | 0.379 | 0.767 | 0.733 |
| Russian | English | 0.131 | 0.777 | 0.801 |

By default fusion counts both retrievers equally, which makes hybrid a safe choice when you
don't know which side suits your data, not a guaranteed win. When you do know, tell it:
`weights={"dense": 4}` lifts hybrid in the English-to-other-language rows above from
0.50-0.62 to 0.74-0.75, while within one language `weights={"dense": 0.25}` keeps hybrid
close to BM25. No single weight was best
everywhere ([sweep](benchmarks/results/fusion_weights.md)), so try a few with
`evaluate(judgments, weights=...)` on your own queries. 240 documents is a small corpus:
read the comparisons, not the totals.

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

Distributed search, a reranker, RAG orchestration. It is a search
library, not a framework.

## Contributing

Bug reports, fixes, languages and benchmarks are welcome. [CONTRIBUTING.md](CONTRIBUTING.md)
covers setup, the checks CI runs and how commits and pull requests are expected to look.

## License

MIT
