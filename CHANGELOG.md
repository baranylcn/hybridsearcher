# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-04

### Added

- `weights` argument on `HybridSearcher.search` and `evaluate`: scale how much BM25 and
  the dense retriever count in hybrid fusion, for example `weights={"dense": 3}`. The
  default is unchanged, both retrievers count equally.
- Cross-language and fusion-weight benchmarks on XQuAD. They show that hybrid search is
  not always better than a single retriever and that the best weight depends on the data.

### Changed

- New project description and a README with a multilingual demo and measured results.

## [0.1.0] - 2026-12-04

First release.

### Added

- `HybridSearcher`: one class, one SQLite file. `add_documents`, `update`, `delete`,
  `get`, `search`, `evaluate`, `flush` and `close`. Changes are saved immediately.
- BM25 search on SQLite FTS5, dense cosine search, and hybrid search fused with
  Reciprocal Rank Fusion. `explain=True` reports each retriever's rank and score.
- Per-document language analysis: Snowball stemming for 32 languages, a 5-character
  prefix for Turkish with Turkish `I` casing, character bigrams for Chinese, Japanese,
  Korean and Thai, accent folding for Latin letters, and one index for mixed languages.
- Metadata filters: equality, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, dotted keys.
- Dense vectors from your own embeddings or from a local ONNX model through
  fastembed, with no PyTorch. Nothing is downloaded or loaded until you pass an embedder.
- Exact search by default and an approximate USearch graph from 250,000 vectors on,
  cached next to the database and rebuilt automatically when stale.
- `HybridSearcher.evaluate`: recall@k, nDCG@k and MRR@k for lexical, dense and hybrid
  search on your own labelled queries.
- Benchmarks: synthetic performance, XQuAD retrieval quality in 12 languages, and the
  Turkish analyzer comparison.
