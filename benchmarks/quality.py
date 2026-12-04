"""Retrieval quality on XQuAD: find the paragraph that answers a question, in 12 languages.

    python benchmarks/quality.py
    python benchmarks/quality.py --languages tr en --no-dense

XQuAD (CC BY-SA 4.0) has the same 240 paragraphs and 1190 questions translated into each
language. Every question has exactly one relevant paragraph. A 240-document corpus is
small, so absolute scores are high; read the comparisons between rows, not the totals.

Experiments:
  1. Lexical search with an English analyzer on every language versus the analyzer that
     matches the language. The first is what a tool that assumes English does.
  2. Turkish queries typed without Turkish letters.
  3. Dense and hybrid search with a multilingual ONNX model (needs the ``embed`` extra).
  4. The effect of pruning frequent query terms, which is switched off on small corpora.

Datasets are downloaded to benchmarks/datasets. Results go to benchmarks/results.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import unicodedata
import urllib.request
from pathlib import Path

from hybridsearcher import HybridSearcher, __version__, lexical
from hybridsearcher.evaluate import Evaluation

HERE = Path(__file__).parent
DATASETS = HERE / "datasets"
RESULTS = HERE / "results"
URL = "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.{}.json"
LANGUAGES = ["en", "tr", "de", "es", "ru", "ro", "el", "ar", "hi", "vi", "zh", "th"]
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
K = 10
# Languages with no stemmer in hybridsearcher use the generic analyzer.
ANALYZER = {"vi": "generic"}


def load(language: str) -> tuple[list[dict], dict[str, list[str]]]:
    """Return documents and ``{question: [paragraph id]}`` judgments."""
    path = DATASETS / f"xquad.{language}.json"
    if not path.exists():
        DATASETS.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(language), path)
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    documents: list[dict] = []
    judgments: dict[str, list[str]] = {}
    for article in data:
        for paragraph in article["paragraphs"]:
            doc_id = f"p{len(documents)}"
            documents.append({"id": doc_id, "text": paragraph["context"]})
            for qa in paragraph["qas"]:
                judgments[qa["question"]] = [doc_id]
    return documents, judgments


_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def without_turkish_letters(text: str) -> str:
    """Simulate a query typed on a keyboard without Turkish letters."""
    return unicodedata.normalize("NFC", text).translate(_ASCII)


def lexical_scores(documents: list[dict], judgments: dict, language: str) -> dict:
    with HybridSearcher(language=language) as searcher:
        searcher.add_documents(documents)
        report = searcher.evaluate(judgments, k=K, modes=["lexical"])
    return as_dict(report, "lexical")


def as_dict(report: Evaluation, mode: str) -> dict:
    scores = report.scores[mode]
    return {"recall": scores.recall, "ndcg": scores.ndcg, "mrr": scores.mrr}


class CachedEmbedder:
    """Embeds each distinct text once so several searchers can share the work."""

    def __init__(self, inner) -> None:
        self.name = inner.name
        self._inner = inner
        self._documents: dict[str, object] = {}
        self._queries: dict[str, object] = {}

    def embed_documents(self, texts):
        import numpy as np

        missing = [text for text in dict.fromkeys(texts) if text not in self._documents]
        if missing:
            self._documents.update(zip(missing, self._inner.embed_documents(missing), strict=True))
        return np.stack([self._documents[text] for text in texts])

    def embed_query(self, text):
        if text not in self._queries:
            self._queries[text] = self._inner.embed_query(text)
        return self._queries[text]


def dense_scores(documents, judgments, language, embedder) -> dict:
    with HybridSearcher(language=language, embedder=embedder) as searcher:
        searcher.add_documents(documents)
        report = searcher.evaluate(judgments, k=K)
    return {mode: as_dict(report, mode) for mode in ("lexical", "dense", "hybrid")}


def pruning_effect(documents, judgments, language) -> dict:
    results = {}
    original = lexical.PRUNE_MIN_DOCS
    try:
        for label, threshold in (("pruned", 0), ("unpruned", 10**9)):
            lexical.PRUNE_MIN_DOCS = threshold
            results[label] = lexical_scores(documents, judgments, language)["mrr"]
    finally:
        lexical.PRUNE_MIN_DOCS = original
    return results


def model_speed(model_name: str, sample: list[str]) -> dict:
    from hybridsearcher.embedding import FastEmbedEmbedder

    embedder = FastEmbedEmbedder(model_name)
    started = time.perf_counter()
    embedder.embed_query("warm up")
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    embedder.embed_documents(sample)
    seconds = time.perf_counter() - started
    return {
        "model": model_name,
        "load_and_first_query_seconds": load_seconds,
        "documents_per_second": len(sample) / seconds,
    }


def versions() -> dict:
    info = {"hybridsearcher": __version__, "python": platform.python_version()}
    info["platform"] = platform.platform()
    for package in ("fastembed", "onnxruntime", "snowballstemmer"):
        try:
            from importlib.metadata import version

            info[package] = version(package)
        except Exception:
            info[package] = "not installed"
    return info


def markdown(report: dict) -> str:
    rows = report["languages"]
    env = report["environment"]
    lines = [
        "# Retrieval quality on XQuAD",
        "",
        f"hybridsearcher {env['hybridsearcher']}, Python {env['python']}, "
        f"snowballstemmer {env['snowballstemmer']}. 240 paragraphs and 1190 questions per "
        f"language, one relevant paragraph per question, MRR@{K}.",
        "",
        "## Lexical search: English analyzer versus the matching analyzer",
        "",
        "| language | English analyzer | matching analyzer | change |",
        "|---|---:|---:|---:|",
    ]
    for language, row in rows.items():
        before, after = row["english_analyzer"]["mrr"], row["matching_analyzer"]["mrr"]
        lines.append(f"| {language} | {before:.3f} | {after:.3f} | {after - before:+.3f} |")
    if "tr" in rows and "tr_without_turkish_letters" in report:
        typed = report["tr_without_turkish_letters"]
        lines += [
            "",
            "## Turkish queries typed without Turkish letters",
            "",
            "| analyzer | normal queries | ASCII-typed queries |",
            "|---|---:|---:|",
            f"| English | {rows['tr']['english_analyzer']['mrr']:.3f} | "
            f"{typed['english_analyzer']['mrr']:.3f} |",
            f"| Turkish | {rows['tr']['matching_analyzer']['mrr']:.3f} | "
            f"{typed['matching_analyzer']['mrr']:.3f} |",
        ]
    dense_rows = {lang: row["dense"] for lang, row in rows.items() if "dense" in row}
    if dense_rows:
        speed = report["model"]
        lines += [
            "",
            f"## Dense and hybrid search ({speed['model']})",
            "",
            f"Model load and first query: {speed['load_and_first_query_seconds']:.1f} s, "
            f"then {speed['documents_per_second']:.0f} paragraphs per second on CPU. "
            "The lexical column uses the matching analyzer.",
            "",
            "| language | lexical | dense | hybrid (RRF) |",
            "|---|---:|---:|---:|",
        ]
        for language, row in dense_rows.items():
            lines.append(
                f"| {language} | {row['lexical']['mrr']:.3f} | {row['dense']['mrr']:.3f} | "
                f"{row['hybrid']['mrr']:.3f} |"
            )
    lines += [
        "",
        "## Pruning frequent query terms",
        "",
        "Large indexes drop terms found in over 20% of documents from the query. Forced on a "
        "240-document corpus, where it is normally off, to see what it costs in quality "
        "(lexical MRR, matching analyzer).",
        "",
        "| language | without pruning | with pruning | change |",
        "|---|---:|---:|---:|",
    ]
    for language, row in rows.items():
        unpruned, pruned = row["pruning"]["unpruned"], row["pruning"]["pruned"]
        lines.append(f"| {language} | {unpruned:.3f} | {pruned:.3f} | {pruned - unpruned:+.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--languages", nargs="+", default=LANGUAGES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()

    embedder = None
    report: dict = {"environment": versions(), "languages": {}}
    if not args.no_dense:
        from hybridsearcher.embedding import FastEmbedEmbedder

        embedder = CachedEmbedder(FastEmbedEmbedder(args.model))
        documents, _ = load(args.languages[0])
        report["model"] = model_speed(args.model, [d["text"] for d in documents])
        print(f"model: {report['model']}", flush=True)

    for language in args.languages:
        print(f"== {language}", flush=True)
        documents, judgments = load(language)
        analyzer = ANALYZER.get(language, language)
        row = {
            "english_analyzer": lexical_scores(documents, judgments, "en"),
            "matching_analyzer": lexical_scores(documents, judgments, analyzer),
            "pruning": pruning_effect(documents, judgments, analyzer),
        }
        if embedder is not None:
            row["dense"] = dense_scores(documents, judgments, analyzer, embedder)
        report["languages"][language] = row
        if language == "tr":
            typed = {without_turkish_letters(q): ids for q, ids in judgments.items()}
            report["tr_without_turkish_letters"] = {
                "english_analyzer": lexical_scores(documents, typed, "en"),
                "matching_analyzer": lexical_scores(documents, typed, "tr"),
            }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "quality.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
