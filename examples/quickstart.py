"""BM25 search with no optional dependencies: pip install hybridsearcher"""

from hybridsearcher import HybridSearcher

with HybridSearcher("notes.db") as searcher:
    searcher.add_documents(
        [
            {"id": "1", "text": "Qdrant is a vector database."},
            {"id": "2", "text": "BM25 is a lexical retrieval algorithm."},
            {"id": "3", "text": "Reciprocal Rank Fusion merges ranked lists."},
        ]
    )

    for result in searcher.search("how does lexical retrieval work?", top_k=2):
        print(f"{result.score:6.2f}  {result.id}  {result.text}")

# Everything is already saved: open the same file later and search again.
with HybridSearcher("notes.db") as searcher:
    print(len(searcher), "documents on disk")
