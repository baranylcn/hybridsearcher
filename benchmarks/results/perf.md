# Performance benchmark

hybridsearcher 0.1.0, Python 3.13.0, Windows-11-10.0.26300-SP0, 8 logical cores, 17.0 GB RAM.
Synthetic corpus: 80 words per document, 384-dimensional clustered vectors, 200 queries, top_k=10. Embedding time is excluded.

| documents | index (s) | docs/s | disk (MB) | exact RSS (MB) | ANN RSS (MB) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1.5 | 686 | 4 | 7 | 16 |
| 10,000 | 9.1 | 1102 | 37 | 22 | 34 |
| 100,000 | 72.1 | 1387 | 360 | 162 | 198 |

Query latency in milliseconds (p50 / p95):

| documents | lexical | dense exact | hybrid exact | dense ANN | hybrid ANN | ANN recall@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 3.3 / 4.4 | 0.3 / 0.6 | 4.3 / 5.9 | 0.4 / 0.8 | 4.6 / 6.7 | 1.000 |
| 10,000 | 3.3 / 10.0 | 1.2 / 1.7 | 4.8 / 10.9 | 1.1 / 1.7 | 5.8 / 13.7 | 0.999 |
| 100,000 | 26.4 / 96.7 | 8.2 / 16.3 | 39.1 / 119.5 | 1.8 / 2.8 | 32.4 / 115.7 | 1.000 |

Open and first dense query, and single-document operations (p50 ms):

| documents | open + first query (s), exact | same, ANN | add | update | delete |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.02 | 0.58 | 0.8 | 0.7 | 0.5 |
| 10,000 | 0.12 | 3.05 | 0.8 | 0.8 | 0.5 |
| 100,000 | 1.17 | 44.90 | 1.6 | 1.5 | 1.0 |
