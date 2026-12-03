"""Word and character-bigram tokenization.

The ``\\w`` class of ``re`` drops combining marks, which splits Devanagari, Thai and Arabic words
apart. The word pattern here keeps every combining mark attached to its base letter.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Scripts written without spaces between words: Thai, Hiragana/Katakana, CJK ideographs,
# Hangul syllables and CJK compatibility ideographs.
_UNSPACED = re.compile(
    "[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
    "\U00020000-\U0002fa1f]+"
)


@lru_cache(maxsize=1)
def _word_pattern() -> re.Pattern[str]:
    ranges: list[list[int]] = []
    for codepoint in range(0x300, 0x20000):
        if unicodedata.category(chr(codepoint)).startswith("M"):
            if ranges and ranges[-1][1] == codepoint - 1:
                ranges[-1][1] = codepoint
            else:
                ranges.append([codepoint, codepoint])
    marks = "".join(f"{re.escape(chr(lo))}-{re.escape(chr(hi))}" for lo, hi in ranges)
    return re.compile(rf"(?:[^\W_]|[{marks}])+")


def words(text: str) -> list[str]:
    """Split text into words: runs of letters, digits and combining marks."""
    return _word_pattern().findall(text)


def split_unspaced(word: str) -> list[str]:
    """Replace runs of unspaced-script characters by overlapping character bigrams.

    A single-character run is kept as is; characters of other scripts stay together.
    """
    pieces: list[str] = []
    position = 0
    for match in _UNSPACED.finditer(word):
        if match.start() > position:
            pieces.append(word[position : match.start()])
        run = match.group()
        pieces.extend([run] if len(run) < 2 else (run[i : i + 2] for i in range(len(run) - 1)))
        position = match.end()
    if position < len(word):
        pieces.append(word[position:])
    return pieces
