"""Synthetic performance benchmark: indexing, query latency, memory and disk.

    python benchmarks/perf.py --sizes 1000 10000 100000

Documents are random pseudo-words with a Zipf-like frequency profile and clustered unit
vectors (about 50 documents per cluster, like topics in real embeddings), so the numbers
describe the engine, not a model or a dataset. Queries are five words of a stored
document plus a noisy copy of its vector, with the embedding step left out: dense and
hybrid latencies exclude model inference, which depends on the model.

Every configuration runs in its own process so memory readings do not contaminate each
other. Results go to benchmarks/results/perf.json and perf.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from hybridsearcher import HybridSearcher, __version__

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
RESULTS = HERE / "results"
VOCAB_SIZE = 30_000
WORDS_PER_DOC = 80
BATCH = 1000
QUERIES = 200
TOP_K = 10


def make_vocab(seed: int) -> list[str]:
    rng = random.Random(seed)
    consonants, vowels = "bcdfghklmnprstvz", "aeiou"
    words: set[str] = set()
    while len(words) < VOCAB_SIZE:
        syllables = rng.choice((2, 3, 3, 4))
        words.add("".join(rng.choice(consonants) + rng.choice(vowels) for _ in range(syllables)))
    return sorted(words)


def zipf_probabilities() -> np.ndarray:
    weights = 1.0 / np.arange(1, VOCAB_SIZE + 1) ** 1.05
    return weights / weights.sum()


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q))


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def disk_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.parent.glob(path.name + "*")) / 1e6


def unit(rows: np.ndarray) -> np.ndarray:
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


# -- worker steps (each runs in a fresh process) ---------------------------------------


def build(size: int, dim: int, workdir: Path) -> dict:
    rng = np.random.default_rng(0)
    vocab, probs = make_vocab(0), zipf_probabilities()
    sample = set(rng.choice(size, size=min(QUERIES, size), replace=False).tolist())
    clusters = max(10, size // 50)
    centers = unit(rng.standard_normal((clusters, dim)))
    queries: list[dict] = []
    db = workdir / "index.db"
    before = rss_mb()
    started = time.perf_counter()
    with HybridSearcher(db, language="en", vector_index="exact") as searcher:
        for start in range(0, size, BATCH):
            count = min(BATCH, size - start)
            words = rng.choice(VOCAB_SIZE, size=(count, WORDS_PER_DOC), p=probs)
            members = rng.integers(0, clusters, size=count)
            spread = rng.standard_normal((count, dim)) * (0.7 / np.sqrt(dim))
            vectors = unit(centers[members] + spread)
            docs = []
            for i in range(count):
                text = " ".join(vocab[w] for w in words[i])
                docs.append({"id": f"d{start + i}", "text": text, "vector": vectors[i]})
                if start + i in sample:
                    query_words = rng.choice(words[i], size=5, replace=False)
                    jitter = rng.standard_normal(dim) * (0.3 / np.sqrt(dim))
                    noisy = unit((vectors[i] + jitter).reshape(1, -1))[0]
                    queries.append(
                        {
                            "id": f"d{start + i}",
                            "text": " ".join(vocab[w] for w in query_words),
                            "vector": noisy.tolist(),
                        }
                    )
            searcher.add_documents(docs)
    seconds = time.perf_counter() - started
    (workdir / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    return {
        "index_seconds": seconds,
        "docs_per_second": size / seconds,
        "disk_mb": disk_mb(db),
        "build_rss_delta_mb": rss_mb() - before,
    }


def latencies(searcher: HybridSearcher, queries: list[dict], mode: str) -> list[float]:
    for query in queries[:10]:
        searcher.search(query["text"], query_vector=query["vector"], mode=mode, top_k=TOP_K)
    timings = []
    for query in queries:
        started = time.perf_counter_ns()
        searcher.search(query["text"], query_vector=query["vector"], mode=mode, top_k=TOP_K)
        timings.append((time.perf_counter_ns() - started) / 1e6)
    return timings


def query_phase(kind: str, workdir: Path, size: int) -> dict:
    queries = json.loads((workdir / "queries.json").read_text(encoding="utf-8"))
    db = workdir / "index.db"
    before = rss_mb()
    opened = time.perf_counter()
    searcher = HybridSearcher(db, vector_index=kind)
    first = queries[0]
    searcher.search(first["text"], query_vector=first["vector"], mode="dense", top_k=TOP_K)
    open_and_first_query = time.perf_counter() - opened
    result: dict = {"open_and_first_dense_query_seconds": open_and_first_query}
    for mode in ("lexical", "dense", "hybrid"):
        timings = latencies(searcher, queries, mode)
        result[f"{mode}_p50_ms"] = percentile(timings, 50)
        result[f"{mode}_p95_ms"] = percentile(timings, 95)
    result["rss_delta_mb"] = rss_mb() - before
    found = {
        q["id"]: [
            r.id
            for r in searcher.search(q["text"], query_vector=q["vector"], mode="dense", top_k=TOP_K)
        ]
        for q in queries
    }
    reference = workdir / "dense_exact.json"
    if kind == "exact":
        reference.write_text(json.dumps(found), encoding="utf-8")
        result.update(incremental_operations(searcher, queries, size))
    else:
        truth = json.loads(reference.read_text(encoding="utf-8"))
        hits = sum(len(set(found[k]) & set(truth[k])) for k in truth)
        result["ann_recall_at_10"] = hits / (TOP_K * len(truth))
    searcher.close()
    result["disk_mb"] = disk_mb(db)
    return result


def incremental_operations(searcher: HybridSearcher, queries: list[dict], size: int) -> dict:
    rng = np.random.default_rng(1)
    adds, updates, deletes = [], [], []
    for i in range(50):
        vector = unit(rng.standard_normal((1, len(queries[0]["vector"]))))[0]
        doc = {"id": f"new{i}", "text": f"fresh document {i} about benchmarks", "vector": vector}
        started = time.perf_counter_ns()
        searcher.add_documents([doc])
        adds.append((time.perf_counter_ns() - started) / 1e6)
    for i in range(50):
        vector = unit(rng.standard_normal((1, len(queries[0]["vector"]))))[0]
        started = time.perf_counter_ns()
        searcher.update(f"new{i}", text=f"edited document {i} about measurements", vector=vector)
        updates.append((time.perf_counter_ns() - started) / 1e6)
    for i in range(50):
        started = time.perf_counter_ns()
        searcher.delete(f"new{i}")
        deletes.append((time.perf_counter_ns() - started) / 1e6)
    return {
        "add_one_p50_ms": percentile(adds, 50),
        "update_one_p50_ms": percentile(updates, 50),
        "delete_one_p50_ms": percentile(deletes, 50),
    }


# -- orchestration ---------------------------------------------------------------------


def run_worker(*args: str) -> dict:
    command = [sys.executable, __file__, "--worker", *args]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(done.stderr)
    return json.loads(done.stdout.strip().splitlines()[-1])


def environment() -> dict:
    return {
        "hybridsearcher": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
    }


def has_usearch() -> bool:
    try:
        import usearch  # noqa: F401
    except ImportError:
        return False
    return True


def markdown(report: dict) -> str:
    env = report["environment"]
    lines = [
        "# Performance benchmark",
        "",
        f"hybridsearcher {env['hybridsearcher']}, Python {env['python']}, {env['platform']}, "
        f"{env['logical_cores']} logical cores, {env['ram_gb']} GB RAM.",
        f"Synthetic corpus: {WORDS_PER_DOC} words per document, {report['dim']}-dimensional "
        f"clustered vectors, {QUERIES} queries, top_k={TOP_K}. Embedding time is excluded.",
        "",
        "| documents | index (s) | docs/s | disk (MB) | exact RSS (MB) | ANN RSS (MB) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for size, row in report["sizes"].items():
        ann = row.get("ann")
        lines.append(
            f"| {int(size):,} | {row['build']['index_seconds']:.1f} | "
            f"{row['build']['docs_per_second']:.0f} | {row['exact']['disk_mb']:.0f} | "
            f"{row['exact']['rss_delta_mb']:.0f} | "
            f"{format(ann['rss_delta_mb'], '.0f') if ann else 'n/a'} |"
        )
    lines += [
        "",
        "Query latency in milliseconds (p50 / p95):",
        "",
        "| documents | lexical | dense exact | hybrid exact | dense ANN | hybrid ANN | "
        "ANN recall@10 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size, row in report["sizes"].items():
        exact, ann = row["exact"], row.get("ann")

        def pair(r: dict, mode: str) -> str:
            return f"{r[mode + '_p50_ms']:.1f} / {r[mode + '_p95_ms']:.1f}"

        lines.append(
            f"| {int(size):,} | {pair(exact, 'lexical')} | {pair(exact, 'dense')} | "
            f"{pair(exact, 'hybrid')} | {pair(ann, 'dense') if ann else 'n/a'} | "
            f"{pair(ann, 'hybrid') if ann else 'n/a'} | "
            f"{format(ann['ann_recall_at_10'], '.3f') if ann else 'n/a'} |"
        )
    lines += [
        "",
        "Open and first dense query, and single-document operations (p50 ms):",
        "",
        "| documents | open + first query (s), exact | same, ANN | add | update | delete |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for size, row in report["sizes"].items():
        exact, ann = row["exact"], row.get("ann")
        lines.append(
            f"| {int(size):,} | {exact['open_and_first_dense_query_seconds']:.2f} | "
            f"{format(ann['open_and_first_dense_query_seconds'], '.2f') if ann else 'n/a'} | "
            f"{exact['add_one_p50_ms']:.1f} | {exact['update_one_p50_ms']:.1f} | "
            f"{exact['delete_one_p50_ms']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--worker", choices=["build", "exact", "ann"])
    parser.add_argument("--size", type=int)
    args = parser.parse_args()

    if args.worker:
        workdir = CACHE / f"perf-{args.size}"
        if args.worker == "build":
            print(json.dumps(build(args.size, args.dim, workdir)))
        else:
            print(json.dumps(query_phase(args.worker, workdir, args.size)))
        return

    report: dict = {"environment": environment(), "dim": args.dim, "sizes": {}}
    for size in args.sizes:
        workdir = CACHE / f"perf-{size}"
        shutil.rmtree(workdir, ignore_errors=True)
        workdir.mkdir(parents=True)
        print(f"== {size:,} documents: building", flush=True)
        row = {"build": run_worker("build", "--size", str(size), "--dim", str(args.dim))}
        print("   exact queries", flush=True)
        row["exact"] = run_worker("exact", "--size", str(size))
        if has_usearch():
            print("   ann queries", flush=True)
            row["ann"] = run_worker("ann", "--size", str(size))
        report["sizes"][str(size)] = row
        shutil.rmtree(workdir, ignore_errors=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "perf.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "perf.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
