import sys

import pytest

from hybridsearcher.embedding import FastEmbedEmbedder, as_embedder, e5_prefixes
from hybridsearcher.errors import MissingDependencyError


def test_e5_models_get_query_and_passage_prefixes():
    assert e5_prefixes("intfloat/multilingual-e5-large") == ("query: ", "passage: ")
    assert e5_prefixes("intfloat/E5-base") == ("query: ", "passage: ")


def test_other_models_get_no_prefix():
    assert e5_prefixes("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") == ("", "")


def test_construction_does_not_import_fastembed(monkeypatch):
    monkeypatch.delitem(sys.modules, "fastembed", raising=False)
    embedder = FastEmbedEmbedder("any/model")
    assert embedder.name == "any/model"
    assert "fastembed" not in sys.modules


def test_as_embedder_wraps_names_and_passes_objects_through():
    assert isinstance(as_embedder("any/model"), FastEmbedEmbedder)
    custom = FastEmbedEmbedder("other/model")
    assert as_embedder(custom) is custom


def test_missing_fastembed_gives_an_install_hint(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(MissingDependencyError, match=r"hybridsearcher\[embed\]"):
        FastEmbedEmbedder("any/model").embed_query("hi")
