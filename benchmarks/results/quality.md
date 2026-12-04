# Retrieval quality on XQuAD

hybridsearcher 0.1.0, Python 3.13.0, snowballstemmer 3.2.1. 240 paragraphs and 1190 questions per language, one relevant paragraph per question, MRR@10.

## Lexical search: English analyzer versus the matching analyzer

| language | English analyzer | matching analyzer | change |
|---|---:|---:|---:|
| en | 0.957 | 0.957 | +0.000 |
| tr | 0.877 | 0.939 | +0.062 |
| de | 0.908 | 0.923 | +0.014 |
| es | 0.943 | 0.952 | +0.009 |
| ru | 0.852 | 0.942 | +0.089 |
| ro | 0.910 | 0.957 | +0.047 |
| el | 0.891 | 0.932 | +0.042 |
| ar | 0.868 | 0.921 | +0.053 |
| hi | 0.932 | 0.948 | +0.016 |
| vi | 0.902 | 0.906 | +0.004 |
| zh | 0.110 | 0.955 | +0.845 |
| th | 0.230 | 0.912 | +0.681 |

## Turkish queries typed without Turkish letters

| analyzer | normal queries | ASCII-typed queries |
|---|---:|---:|
| English | 0.877 | 0.867 |
| Turkish | 0.939 | 0.939 |

## Dense and hybrid search (sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)

Model load and first query: 5.4 s, then 15 paragraphs per second on CPU. The lexical column uses the matching analyzer.

| language | lexical | dense | hybrid (RRF) |
|---|---:|---:|---:|
| en | 0.957 | 0.859 | 0.943 |
| tr | 0.939 | 0.791 | 0.914 |
| de | 0.923 | 0.806 | 0.907 |
| es | 0.952 | 0.808 | 0.911 |
| ru | 0.942 | 0.809 | 0.920 |
| ro | 0.957 | 0.807 | 0.920 |
| el | 0.932 | 0.763 | 0.891 |
| ar | 0.921 | 0.733 | 0.869 |
| hi | 0.948 | 0.741 | 0.885 |
| vi | 0.906 | 0.808 | 0.906 |
| zh | 0.955 | 0.818 | 0.934 |
| th | 0.912 | 0.772 | 0.898 |

## Pruning frequent query terms

Large indexes drop terms found in over 20% of documents from the query. Forced on a 240-document corpus, where it is normally off, to see what it costs in quality (lexical MRR, matching analyzer).

| language | without pruning | with pruning | change |
|---|---:|---:|---:|
| en | 0.957 | 0.956 | -0.001 |
| tr | 0.939 | 0.938 | -0.001 |
| de | 0.923 | 0.924 | +0.001 |
| es | 0.952 | 0.952 | -0.001 |
| ru | 0.942 | 0.942 | +0.000 |
| ro | 0.957 | 0.954 | -0.003 |
| el | 0.932 | 0.928 | -0.004 |
| ar | 0.921 | 0.925 | +0.004 |
| hi | 0.948 | 0.945 | -0.003 |
| vi | 0.906 | 0.906 | +0.000 |
| zh | 0.955 | 0.955 | +0.000 |
| th | 0.912 | 0.912 | +0.000 |
