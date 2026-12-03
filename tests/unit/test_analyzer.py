import pytest

from hybridsearcher.analysis import Analyzer, get_analyzer
from hybridsearcher.errors import UnsupportedLanguageError


def test_english_stems_and_lowercases():
    assert get_analyzer("en").terms("Running runs, RAN!") == ["run", "run", "ran"]


def test_turkish_uses_dotless_i_casing_and_prefix():
    assert get_analyzer("tr").terms("İstanbul'daki Kitapları") == ["istan", "daki", "kitap"]


def test_turkish_documents_match_queries_typed_without_turkish_letters():
    analyzer = get_analyzer("tr")
    assert analyzer.terms("çalışıyor") == analyzer.terms("calisiyor") == ["calis"]
    assert analyzer.terms("ÖĞRENCİLER") == analyzer.terms("ogrenciler")


def test_russian_uses_snowball_stemmer():
    analyzer = get_analyzer("ru")
    assert analyzer.terms("книги") == analyzer.terms("книга")


def test_german_folds_umlauts_after_stemming():
    assert get_analyzer("de").terms("Häuser") == get_analyzer("de").terms("hauser")


def test_chinese_becomes_character_bigrams():
    assert get_analyzer("zh").terms("东京大学") == ["东京", "京大", "大学"]


def test_thai_is_not_one_giant_token():
    assert len(get_analyzer("th").terms("ภาษาไทยดีมาก")) > 3


def test_generic_only_normalizes_and_folds():
    assert get_analyzer("generic").terms("Café Crème, हिन्दी") == ["cafe", "creme", "हिन्दी"]


def test_empty_text_has_no_terms():
    assert get_analyzer("en").terms("") == []
    assert get_analyzer("en").terms("... !!!") == []


def test_language_names_and_codes_share_one_instance():
    assert get_analyzer("turkish") is get_analyzer("tr-TR")


def test_unknown_language_is_rejected():
    with pytest.raises(UnsupportedLanguageError):
        Analyzer("klingon")
