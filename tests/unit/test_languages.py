import pytest

from hybridsearcher.analysis.languages import (
    resolve_language,
    strategy_for,
    supported_languages,
)
from hybridsearcher.errors import UnsupportedLanguageError


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("tr", "tr"),
        ("TR", "tr"),
        ("tr-TR", "tr"),
        ("pt_BR", "pt"),
        ("turkish", "tr"),
        ("English", "en"),
        ("nb", "no"),
        ("generic", "generic"),
        ("und", "generic"),
        ("zh-Hans", "zh"),
    ],
)
def test_resolve_language(given, expected):
    assert resolve_language(given) == expected


def test_unknown_language_points_to_generic():
    with pytest.raises(UnsupportedLanguageError, match="generic"):
        resolve_language("xx")


def test_supported_languages_cover_the_documented_set():
    codes = supported_languages()
    assert codes == sorted(codes)
    for code in (
        "en",
        "tr",
        "de",
        "ru",
        "ar",
        "hi",
        "pl",
        "cs",
        "uk",
        "zh",
        "ja",
        "ko",
        "th",
        "generic",
    ):
        assert code in codes


def test_strategies():
    assert strategy_for("tr").kind == "prefix"
    assert strategy_for("tr").prefix_length == 5
    assert strategy_for("zh").kind == "bigram"
    assert strategy_for("en").kind == "snowball"
    assert strategy_for("en").snowball_name == "english"
    assert strategy_for("generic").kind == "plain"
