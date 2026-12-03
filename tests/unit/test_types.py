import pytest

from hybridsearcher.types import Document


def test_coerce_from_mapping_applies_defaults():
    doc = Document.coerce({"id": "1", "text": "hello"})
    assert doc == Document(id="1", text="hello")
    assert doc.metadata == {}
    assert doc.language is None


def test_coerce_keeps_document_instances():
    original = Document(id="1", text="hello", language="tr")
    assert Document.coerce(original) is original


def test_coerce_copies_metadata():
    meta = {"year": 2024}
    doc = Document.coerce({"id": "1", "text": "x", "metadata": meta})
    meta["year"] = 1999
    assert doc.metadata == {"year": 2024}


@pytest.mark.parametrize(
    "bad",
    [
        {"text": "no id"},
        {"id": "1"},
        {"id": "1", "text": "x", "extra": 1},
        {"id": "", "text": "x"},
        {"id": 7, "text": "x"},
        {"id": "1", "text": 5},
    ],
)
def test_coerce_rejects_invalid_documents(bad):
    with pytest.raises(TypeError):
        Document.coerce(bad)
