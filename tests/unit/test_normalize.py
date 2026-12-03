import pytest

from hybridsearcher.analysis.normalize import fold, normalize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ISPARTA", "ısparta"),
        ("İSTANBUL", "istanbul"),
        ("Ilk İş", "ılk iş"),
    ],
)
def test_turkish_casing(text, expected):
    assert normalize(text, "tr") == expected


def test_plain_lower_gets_turkish_wrong():
    assert "İSTANBUL".lower() != "istanbul"


def test_default_casing_is_not_turkish():
    assert normalize("ISPARTA", "en") == "isparta"
    assert normalize("ISPARTA") == "isparta"


def test_nfkc_composes_decomposed_input():
    assert normalize("café") == "café"
    assert normalize("İ", "tr") == "i"


def test_casefold_expands_german_sharp_s():
    assert normalize("Straße") == "strasse"


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("çalışıyor", "calisiyor"),
        ("öğrenci", "ogrenci"),
        ("naïve", "naive"),
        ("łódź", "lodz"),
        ("æble", "aeble"),
        ("plain", "plain"),
    ],
)
def test_fold_latin_accents(token, expected):
    assert fold(token) == expected


@pytest.mark.parametrize("token", ["हिन्दी", "книга", "й", "东京", "ไทย"])
def test_fold_keeps_other_scripts_intact(token):
    assert fold(token) == token
