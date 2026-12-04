"""Language registry: which analysis strategy each language code gets."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import snowballstemmer

from hybridsearcher.errors import UnsupportedLanguageError

GENERIC = "generic"

# ISO 639-1 code -> Snowball algorithm name.
_SNOWBALL_CODES = {
    "ar": "arabic",
    "ca": "catalan",
    "cs": "czech",
    "da": "danish",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "et": "estonian",
    "eu": "basque",
    "fa": "persian",
    "fi": "finnish",
    "fr": "french",
    "ga": "irish",
    "hi": "hindi",
    "hu": "hungarian",
    "hy": "armenian",
    "id": "indonesian",
    "it": "italian",
    "lt": "lithuanian",
    "ne": "nepali",
    "nl": "dutch",
    "no": "norwegian",
    "pl": "polish",
    "pt": "portuguese",
    "ro": "romanian",
    "ru": "russian",
    "sr": "serbian",
    "sv": "swedish",
    "ta": "tamil",
    "uk": "ukrainian",
    "yi": "yiddish",
}

# Turkish is agglutinative. On XQuAD-tr, a 5-character prefix beat the Snowball stemmer
# (MRR 0.940 vs 0.924) and, unlike it, is unaffected by queries typed without Turkish
# letters. See docs/design.md.
_PREFIX_LENGTHS = {"tr": 5}

# Scripts without spaces between words: character bigrams.
_BIGRAM_CODES = frozenset({"ja", "ko", "th", "zh"})

# Normalization and folding only.
_PLAIN_CODES = frozenset({"az", GENERIC})

_ALIASES = {"norwegian": "no", "nb": "no", "nn": "no", "turkish": "tr", "und": GENERIC}


@dataclass(frozen=True, slots=True)
class Strategy:
    """How tokens of one language are reduced to index terms."""

    kind: Literal["snowball", "prefix", "bigram", "plain"]
    snowball_name: str = ""
    prefix_length: int = 0


@lru_cache(maxsize=1)
def _snowball_codes() -> dict[str, str]:
    available = set(snowballstemmer.algorithms())
    return {code: name for code, name in _SNOWBALL_CODES.items() if name in available}


@lru_cache(maxsize=1)
def _names_to_codes() -> dict[str, str]:
    names = {name: code for code, name in _snowball_codes().items() if name != "norwegian"}
    names.update(_ALIASES)
    return names


def supported_languages() -> list[str]:
    """Language codes accepted by :func:`resolve_language`, sorted."""
    codes = set(_snowball_codes()) | set(_PREFIX_LENGTHS) | _BIGRAM_CODES | _PLAIN_CODES
    return sorted(codes)


def resolve_language(language: str) -> str:
    """Return the canonical code for a language code or English name.

    Accepts ``"tr"``, ``"TR"``, ``"tr-TR"``, ``"pt_BR"`` and ``"turkish"``. Use
    ``"generic"`` for languages without an analyzer. Raises UnsupportedLanguageError
    otherwise.
    """
    key = language.strip().lower().replace("_", "-")
    head = key.split("-", 1)[0]
    for candidate in (key, head):
        candidate = _ALIASES.get(candidate, candidate)
        if candidate in supported_languages():
            return candidate
        if candidate in _names_to_codes():
            return _names_to_codes()[candidate]
    raise UnsupportedLanguageError(
        f"no analyzer for language {language!r}. Supported: {', '.join(supported_languages())}. "
        f"Use {GENERIC!r} for other languages."
    )


def strategy_for(code: str) -> Strategy:
    """Analysis strategy for a canonical language code."""
    if code in _PREFIX_LENGTHS:
        return Strategy("prefix", prefix_length=_PREFIX_LENGTHS[code])
    if code in _BIGRAM_CODES:
        return Strategy("bigram")
    if code in _snowball_codes():
        return Strategy("snowball", snowball_name=_snowball_codes()[code])
    return Strategy("plain")
