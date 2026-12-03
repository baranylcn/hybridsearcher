"""Unicode normalization, language-aware casing and accent folding."""

from __future__ import annotations

import unicodedata
from functools import lru_cache

_TURKIC = frozenset({"tr", "az"})

# Letters that do not decompose under NFKD but should fold to plain ASCII.
_SPECIAL_FOLDS = {
    "\u0131": "i",  # dotless i
    "\u00f8": "o",
    "\u0142": "l",
    "\u0111": "d",
    "\u00f0": "d",
    "\u00e6": "ae",
    "\u0153": "oe",
    "\u00fe": "th",
}


def normalize(text: str, language: str = "") -> str:
    """NFKC-normalize and lowercase ``text``.

    Turkic languages use their own casing: ``I`` lowercases to the dotless ``i``
    and ``I`` with a dot above lowercases to ``i``, which plain ``str.lower`` gets
    wrong.
    """
    text = unicodedata.normalize("NFKC", text)
    if language in _TURKIC:
        text = text.replace("\u0130", "i").replace("I", "\u0131")
    return text.casefold()


@lru_cache(maxsize=8192)
def _fold_char(char: str) -> str:
    if ord(char) < 128:
        return char
    special = _SPECIAL_FOLDS.get(char)
    if special is not None:
        return special
    decomposed = unicodedata.normalize("NFKD", char)
    if decomposed != char and unicodedata.name(decomposed[0], "").startswith("LATIN"):
        return "".join(c for c in decomposed if not unicodedata.category(c).startswith("M"))
    return char


def fold(token: str) -> str:
    """Strip accents from Latin letters, leaving every other script untouched.

    Marks that belong to other scripts (Devanagari vowel signs, Thai tone marks,
    Arabic points) carry meaning and are kept.
    """
    return "".join(map(_fold_char, token))
