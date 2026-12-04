"""One index, several languages: each document is analyzed in its own language."""

from hybridsearcher import HybridSearcher

documents = [
    {"id": "tr-1", "language": "tr", "text": "Öğrenciler kütüphanede kitap okuyor."},
    {"id": "tr-2", "language": "tr", "text": "İstanbul'da çalışıyorum ve Ankara'ya gidiyorum."},
    {"id": "en-1", "language": "en", "text": "The students are reading books in the library."},
    {"id": "de-1", "language": "de", "text": "Die Studenten lesen Bücher in der Bibliothek."},
    {"id": "zh-1", "language": "zh", "text": "学生们在图书馆里看书。"},
]

with HybridSearcher() as searcher:  # no path: a throwaway in-memory index
    searcher.add_documents(documents)

    queries = [
        "kitap okumak",  # Turkish stem
        "calisiyorum",  # Turkish typed without Turkish letters
        "ISTANBUL",  # capital dotted I
        "book",  # English stem
        "Buecher",  # German with umlaut written out
        "图书馆",  # Chinese, matched by character bigrams
    ]
    for query in queries:
        hits = [result.id for result in searcher.search(query, top_k=3)]
        print(f"{query!r:14} -> {hits}")
