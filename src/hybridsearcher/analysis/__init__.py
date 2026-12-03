"""Language-aware text analysis: text in, index terms out."""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import cache, lru_cache

import snowballstemmer

from hybridsearcher.analysis.languages import (
    GENERIC,
    resolve_language,
    strategy_for,
    supported_languages,
)
from hybridsearcher.analysis.normalize import fold, normalize
from hybridsearcher.analysis.tokenize import split_unspaced, words

__all__ = ["GENERIC", "Analyzer", "get_analyzer", "resolve_language", "supported_languages"]


def _cached_stemmer(algorithm: str) -> Callable[[str], str]:
    # Snowball stemmers keep internal state, so uncached calls take a lock.
    stemmer = snowballstemmer.stemmer(algorithm)
    lock = threading.Lock()

    @lru_cache(maxsize=100_000)
    def stem(word: str) -> str:
        with lock:
            return stemmer.stemWord(word)

    return stem


class Analyzer:
    """Turns text into index terms for one language. Safe to share between threads."""

    def __init__(self, language: str) -> None:
        self.language = resolve_language(language)
        self._strategy = strategy_for(self.language)
        self._stem = (
            _cached_stemmer(self._strategy.snowball_name)
            if self._strategy.kind == "snowball"
            else None
        )

    def terms(self, text: str) -> list[str]:
        """Normalize, tokenize, reduce and accent-fold ``text``."""
        tokens = words(normalize(text, self.language))
        kind = self._strategy.kind
        if kind == "prefix":
            length = self._strategy.prefix_length
            return [fold(token[:length]) for token in tokens]
        if kind == "bigram":
            return [fold(piece) for token in tokens for piece in split_unspaced(token)]
        if self._stem is not None:
            return [fold(self._stem(token)) for token in tokens]
        return [fold(token) for token in tokens]


@cache
def _analyzer(code: str) -> Analyzer:
    return Analyzer(code)


def get_analyzer(language: str) -> Analyzer:
    """Shared Analyzer instance for a language code or English name."""
    return _analyzer(resolve_language(language))
