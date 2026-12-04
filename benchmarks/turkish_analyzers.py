"""Why the Turkish analyzer is a 5-character prefix: a comparison of reduction strategies.

    python benchmarks/turkish_analyzers.py

Scores plain BM25 on XQuAD-tr (1190 questions, 240 paragraphs) with each way of reducing
Turkish words to index terms, once with normal queries and once with queries typed
without Turkish letters. It builds its own small BM25 so strategies can be swapped
without touching the library. Results go to benchmarks/results/turkish_analyzers.md.

One dataset is thin evidence. Treat the ranking as the best available, not as settled.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import snowballstemmer
from quality import load, without_turkish_letters

from hybridsearcher.analysis.normalize import fold, normalize
from hybridsearcher.analysis.tokenize import words

RESULTS = Path(__file__).parent / "results"
K1, B = 1.2, 0.75

Analyzer = Callable[[str], list[str]]


def tokens(text: str, turkic: bool = True) -> list[str]:
    return words(normalize(text, "tr" if turkic else "en"))


def strategies() -> dict[str, Analyzer]:
    turkish_stem = snowballstemmer.stemmer("turkish").stemWord
    english_stem = snowballstemmer.stemmer("english").stemWord
    result: dict[str, Analyzer] = {
        "lowercase only": lambda t: words(t.lower()),
        "Turkish casing": tokens,
        "casing + accent folding": lambda t: [fold(w) for w in tokens(t)],
        "Snowball Turkish + folding": lambda t: [fold(turkish_stem(w)) for w in tokens(t)],
        "English analyzer": lambda t: [fold(english_stem(w)) for w in tokens(t, turkic=False)],
    }
    for length in (4, 5, 6, 7):
        result[f"{length}-character prefix + folding"] = lambda t, n=length: [
            fold(w[:n]) for w in tokens(t)
        ]
    return result


def mrr(documents: list[str], queries: list[tuple[str, int]], analyze: Analyzer) -> float:
    frequencies = [Counter(analyze(text)) for text in documents]
    lengths = [sum(f.values()) for f in frequencies]
    average = sum(lengths) / len(documents)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for doc, freq in enumerate(frequencies):
        for term, count in freq.items():
            postings[term].append((doc, count))
    total = 0.0
    for question, gold in queries:
        scores: dict[int, float] = defaultdict(float)
        for term in set(analyze(question)):
            hits = postings.get(term, [])
            idf = math.log(1 + (len(documents) - len(hits) + 0.5) / (len(hits) + 0.5))
            for doc, count in hits:
                norm = count + K1 * (1 - B + B * lengths[doc] / average)
                scores[doc] += idf * count * (K1 + 1) / norm
        ranked = sorted(scores, key=lambda d: -scores[d])
        if gold in ranked:
            total += 1 / (ranked.index(gold) + 1)
    return total / len(queries)


def main() -> None:
    documents, judgments = load("tr")
    texts = [d["text"] for d in documents]
    index = {d["id"]: i for i, d in enumerate(documents)}
    queries = [(q, index[ids[0]]) for q, ids in judgments.items()]
    typed = [(without_turkish_letters(q), gold) for q, gold in queries]
    lines = [
        "# Turkish analyzer strategies on XQuAD-tr",
        "",
        "Plain BM25, MRR over 1190 questions and 240 paragraphs.",
        "",
        "| strategy | normal queries | queries typed without Turkish letters |",
        "|---|---:|---:|",
    ]
    for name, analyze in strategies().items():
        lines.append(
            f"| {name} | {mrr(texts, queries, analyze):.3f} | {mrr(texts, typed, analyze):.3f} |"
        )
    report = "\n".join(lines) + "\n"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "turkish_analyzers.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
