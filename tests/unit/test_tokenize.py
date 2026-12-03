from hybridsearcher.analysis.tokenize import split_unspaced, words


def test_words_split_on_punctuation_and_underscore():
    assert words("don't stop_me 3.14!") == ["don", "t", "stop", "me", "3", "14"]


def test_words_keep_devanagari_vowel_signs_attached():
    assert words("हिन्दी भाषा") == ["हिन्दी", "भाषा"]


def test_words_keep_thai_tone_marks_attached():
    assert words("ภาษาไทย ดี") == ["ภาษาไทย", "ดี"]


def test_words_handle_turkish_letters():
    assert words("Çalışıyor, öğrenci.") == ["Çalışıyor", "öğrenci"]


def test_words_of_empty_or_symbol_only_text():
    assert words("") == []
    assert words("... --- !!!") == []


def test_split_unspaced_makes_overlapping_bigrams():
    assert split_unspaced("东京大学") == ["东京", "京大", "大学"]


def test_split_unspaced_keeps_single_character_runs():
    assert split_unspaced("东") == ["东"]


def test_split_unspaced_separates_mixed_scripts():
    assert split_unspaced("ai东京大学2024") == ["ai", "东京", "京大", "大学", "2024"]


def test_split_unspaced_leaves_spaced_scripts_alone():
    assert split_unspaced("istanbul") == ["istanbul"]
    assert split_unspaced("книга") == ["книга"]
