# Benchmarks

Four scripts, all reproducible. Results are committed in `results/`; datasets and caches
are not.

```
pip install -e ".[all]" --group bench
python benchmarks/perf.py        # synthetic: indexing, latency, memory, disk
python benchmarks/quality.py     # XQuAD: retrieval quality in 12 languages
python benchmarks/crosslingual.py  # XQuAD: questions in one language, paragraphs in another
python benchmarks/fusion_weights.py  # XQuAD: hybrid MRR for different fusion weights
```

| script | measures | data |
|---|---|---|
| `perf.py` | indexing speed, p50/p95 query latency, RSS, disk, ANN recall, single-document add/update/delete | generated: Zipf-distributed pseudo-words, clustered random vectors |
| `quality.py` | MRR / nDCG / recall@10 of lexical, dense and hybrid search, and of the analyzers | [XQuAD](https://github.com/google-deepmind/xquad), downloaded to `datasets/` |
| `crosslingual.py` | MRR@10 of lexical, dense and hybrid search when the question and the paragraphs are in different languages | XQuAD again: the same paragraphs exist in every language |
| `fusion_weights.py` | hybrid MRR@10 as the dense weight goes from 0.25 to 4, within one language and across languages | XQuAD |

`perf.py` runs every configuration in its own process so memory readings are not mixed.
Dense and hybrid latencies exclude embedding time, which depends on the model.

The tables in `results/` name the machine, Python version and package versions they were
produced with. Numbers from another machine will differ; compare ratios, not totals.
