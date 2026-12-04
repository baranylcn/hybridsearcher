# Cross-language retrieval on XQuAD

hybridsearcher 0.1.0, Python 3.13.0, model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. 1190 questions in one language against the 240 paragraphs in another, one relevant paragraph per question, MRR@10.

| questions | paragraphs | lexical | dense | hybrid (RRF) |
|---|---|---:|---:|---:|
| en | tr | 0.377 | 0.812 | 0.615 |
| en | de | 0.441 | 0.827 | 0.643 |
| en | ru | 0.140 | 0.804 | 0.522 |
| en | ar | 0.074 | 0.775 | 0.711 |
| en | hi | 0.109 | 0.774 | 0.585 |
| en | zh | 0.118 | 0.798 | 0.501 |
| tr | en | 0.379 | 0.767 | 0.733 |
| ru | en | 0.131 | 0.777 | 0.801 |
| zh | en | 0.038 | 0.766 | 0.769 |
| tr | de | 0.371 | 0.759 | 0.742 |
