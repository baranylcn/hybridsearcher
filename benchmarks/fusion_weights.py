"""How much should each retriever count in hybrid fusion?

    python benchmarks/fusion_weights.py

Sweeps the dense weight (the lexical weight stays 1) on XQuAD, both within one language
and across languages, and prints hybrid MRR@10 next to the two single retrievers. If one
weight were best everywhere it could be the default; the table shows whether it is.
Needs the ``embed`` extra. Results go to benchmarks/results.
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
    load,
    versions,
)

from hybridsearcher import HybridSearcher
from hybridsearcher.embedding import FastEmbedEmbedder

# (question language, paragraph language)
SCENARIOS = [
    ("en", "en"),
    ("tr", "tr"),
    ("ru", "ru"),
    ("zh", "zh"),
    ("ar", "ar"),
    ("en", "tr"),
    ("en", "ru"),
    ("en", "zh"),
    ("tr", "en"),
    ("ru", "en"),
]
DENSE_WEIGHTS = [0.25, 0.5, 1, 2, 4]


def sweep(questions: str, paragraphs: str, embedder: CachedEmbedder) -> dict:
    documents, _ = load(paragraphs)
    _, judgments = load(questions)
    with HybridSearcher(language=ANALYZER.get(paragraphs, paragraphs), embedder=embedder) as s:
        s.add_documents(documents)
        report = s.evaluate(judgments, k=K)
        row = {
            "lexical": report.scores["lexical"].mrr,
            "dense": report.scores["dense"].mrr,
        }
        for weight in DENSE_WEIGHTS:
            hybrid = s.evaluate(judgments, k=K, modes=["hybrid"], weights={"dense": weight})
            row[f"dense x{weight:g}"] = hybrid.scores["hybrid"].mrr
    return row


def markdown(report: dict) -> str:
    env = report["environment"]
    columns = ["lexical", "dense"] + [f"dense x{w:g}" for w in DENSE_WEIGHTS]
    lines = [
        "# Hybrid fusion weights on XQuAD",
        "",
        f"hybridsearcher {env['hybridsearcher']}, Python {env['python']}, model "
        f"{report['model']}. MRR@{K}. `dense xN` is hybrid search where the dense retriever "
        "counts N times as much as BM25; `dense x1` is the default. The best hybrid weight "
        "in each row is in bold.",
        "",
        "| questions | paragraphs | " + " | ".join(columns) + " |",
        "|---|---|" + "---:|" * len(columns),
    ]
    for pair, row in report["scenarios"].items():
        asked, found = pair.split("->")
        best = max(row[c] for c in columns[2:])
        cells = [
            f"**{row[c]:.3f}**" if c.startswith("dense x") and row[c] == best else f"{row[c]:.3f}"
            for c in columns
        ]
        lines.append(f"| {asked} | {found} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    embedder = CachedEmbedder(FastEmbedEmbedder(args.model))
    report: dict = {"environment": versions(), "model": args.model, "scenarios": {}}
    for asked, found in SCENARIOS:
        print(f"== {asked} -> {found}", flush=True)
        report["scenarios"][f"{asked}->{found}"] = sweep(asked, found, embedder)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fusion_weights.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "fusion_weights.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
