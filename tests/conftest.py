import re
import zlib

import pytest


class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder: shared words mean similar vectors."""

    dimension = 256

    def __init__(self, name: str = "fake/bow-256") -> None:
        self.name = name
        self.document_calls = 0
        self.query_calls = 0

    def _embed(self, text: str):
        import numpy as np

        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(token.encode()) % self.dimension] += 1.0
        return vector

    def embed_documents(self, texts):
        import numpy as np

        self.document_calls += len(texts)
        return np.stack([self._embed(text) for text in texts])

    def embed_query(self, text):
        self.query_calls += 1
        return self._embed(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()
