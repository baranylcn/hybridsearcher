"""Hybrid search with a local ONNX embedding model: pip install 'hybridsearcher[embed]'

The first run downloads the model (about 220 MB) and loads it, which takes a while.
Nothing is downloaded or loaded unless you pass an embedder.
"""

from hybridsearcher import HybridSearcher

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

documents = [
    {"id": "1", "text": "Qdrant is a vector database."},
    {"id": "2", "text": "BM25 is a lexical retrieval algorithm."},
    {"id": "3", "text": "Köpekler harika evcil hayvanlardır.", "language": "tr"},
    {"id": "4", "text": "Dogs are wonderful pets."},
]

with HybridSearcher("hybrid.db", embedder=MODEL) as searcher:
    searcher.add_documents(documents)

    # explain=True shows what each retriever contributed to the fused ranking.
    for result in searcher.search("what is vector search?", top_k=3, explain=True):
        why = result.explain
        print(
            f"{result.score:.4f}  {result.id}  "
            f"bm25 rank={why.lexical_rank}  dense rank={why.dense_rank}  {result.text}"
        )

    # Measure instead of guessing: compare lexical, dense and hybrid on your own queries.
    judgments = {
        "what is vector search?": ["1"],
        "lexical ranking": ["2"],
        "evcil hayvanlar": ["3", "4"],
    }
    print(searcher.evaluate(judgments, k=3))
