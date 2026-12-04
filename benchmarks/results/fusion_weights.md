# Hybrid fusion weights on XQuAD

hybridsearcher 0.1.0, Python 3.13.0, model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. MRR@10. `dense xN` is hybrid search where the dense retriever counts N times as much as BM25; `dense x1` is the default. The best hybrid weight in each row is in bold.

| questions | paragraphs | lexical | dense | dense x0.25 | dense x0.5 | dense x1 | dense x2 | dense x4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| en | en | 0.957 | 0.859 | **0.958** | 0.954 | 0.943 | 0.913 | 0.897 |
| tr | tr | 0.939 | 0.791 | **0.930** | 0.927 | 0.914 | 0.877 | 0.855 |
| ru | ru | 0.942 | 0.809 | **0.934** | 0.929 | 0.920 | 0.888 | 0.867 |
| zh | zh | 0.955 | 0.818 | **0.949** | 0.946 | 0.934 | 0.893 | 0.878 |
| ar | ar | 0.921 | 0.733 | **0.906** | 0.892 | 0.869 | 0.835 | 0.807 |
| en | tr | 0.377 | 0.812 | 0.522 | 0.547 | 0.615 | 0.675 | **0.747** |
| en | ru | 0.140 | 0.804 | 0.425 | 0.432 | 0.522 | 0.654 | **0.751** |
| en | zh | 0.118 | 0.798 | 0.413 | 0.420 | 0.501 | 0.655 | **0.741** |
| tr | en | 0.379 | 0.767 | 0.705 | 0.716 | 0.733 | 0.776 | **0.793** |
| ru | en | 0.131 | 0.777 | 0.795 | 0.798 | 0.801 | **0.803** | 0.800 |
