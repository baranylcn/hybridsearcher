"""Cross-language retrieval: ask in one language, find the paragraph in another.

    python benchmarks/crosslingual.py
    python benchmarks/crosslingual.py --model intfloat/multilingual-e5-large

XQuAD has the same 240 paragraphs and 1190 questions in every language, so a question in
one language has exactly one relevant paragraph in the others. Lexical search can only
match names, numbers and borrowed words across languages; a multilingual embedding model
can match meaning. This is where hybrid search is expected to pay off, and the script
measures whether it does. Needs the ``embed`` extra. Results go to benchmarks/results.
"""

from __future__ import annotations

import argparse
import json

from quality import (
    ANALYZER,
    DEFAULT_MODEL,
    RESULTS,
    CachedEmbedder,
    K,
    as_dict,
    load,
    versions,
)

from hybridsearcher import HybridSearcher
from hybridsearcher.embedding import FastEmbedEmbedder

# (question language, document language)
PAIRS = [
    ("en", "tr"),
    ("en", "de"),
    ("en", "ru"),
    ("en", "ar"),
    ("en", "hi"),
    ("en", "zh"),
    ("tr", "en"),
    ("ru", "en"),
    ("zh", "en"),
    ("tr", "de"),
]


def score(questions: str, documents: str, embedder: CachedEmbedder) -> dict:
    """Search ``documents``-language paragraphs with ``questions``-language questions."""
    paragraphs, _ = load(documents)
    _, judgments = load(questions)
    analyzer = ANALYZER.get(documents, documents)
    with HybridSearcher(language=analyzer, embedder=embedder) as searcher:
        searcher.add_documents(paragraphs)
        report = searcher.evaluate(judgments, k=K)
    return {mode: as_dict(report, mode) for mode in ("lexical", "dense", "hybrid")}


def markdown(report: dict) -> str:
    env = report["environment"]
    lines = [
        "# Cross-language retrieval on XQuAD",
        "",
        f"hybridsearcher {env['hybridsearcher']}, Python {env['python']}, model "
        f"{report['model']}. 1190 questions in one language against the 240 paragraphs in "
        f"another, one relevant paragraph per question, MRR@{K}.",
        "",
        "| questions | paragraphs | lexical | dense | hybrid (RRF) |",
        "|---|---|---:|---:|---:|",
    ]
    for pair, row in report["pairs"].items():
        asked, found = pair.split("->")
        lines.append(
            f"| {asked} | {found} | {row['lexical']['mrr']:.3f} | {row['dense']['mrr']:.3f} | "
            f"{row['hybrid']['mrr']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    embedder = CachedEmbedder(FastEmbedEmbedder(args.model))
    report: dict = {"environment": versions(), "model": args.model, "pairs": {}}
    for asked, found in PAIRS:
        print(f"== {asked} -> {found}", flush=True)
        report["pairs"][f"{asked}->{found}"] = score(asked, found, embedder)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "crosslingual.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "crosslingual.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
