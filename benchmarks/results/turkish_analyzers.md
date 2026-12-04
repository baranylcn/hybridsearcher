# Turkish analyzer strategies on XQuAD-tr

Plain BM25, MRR over 1190 questions and 240 paragraphs.

| strategy | normal queries | queries typed without Turkish letters |
|---|---:|---:|
| lowercase only | 0.875 | 0.750 |
| Turkish casing | 0.876 | 0.746 |
| casing + accent folding | 0.875 | 0.875 |
| Snowball Turkish + folding | 0.923 | 0.898 |
| English analyzer | 0.878 | 0.867 |
| 4-character prefix + folding | 0.936 | 0.936 |
| 5-character prefix + folding | 0.941 | 0.941 |
| 6-character prefix + folding | 0.931 | 0.931 |
| 7-character prefix + folding | 0.922 | 0.922 |
