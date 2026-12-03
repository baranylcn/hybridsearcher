import json
import sqlite3

import pytest

from hybridsearcher.filters import compile_filter

ROWS = [
    {"name": "a", "year": 2019, "lang": "tr", "tag": "x", "draft": True, "author": {"name": "Ada"}},
    {"name": "b", "year": 2021, "lang": "en", "tag": "y", "draft": False, "author": {"name": "Bo"}},
    {"name": "c", "year": 2023, "lang": "tr", "tag": "z"},
    {"name": "d", "lang": "en"},
]


@pytest.fixture
def match():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE d (metadata TEXT)")
    conn.executemany("INSERT INTO d VALUES (?)", [(json.dumps(row),) for row in ROWS])

    def run(flt):
        condition, params = compile_filter(flt)
        sql = f"SELECT json_extract(metadata, '$.name') FROM d WHERE {condition}"
        rows = conn.execute(sql, params)
        return sorted(name for (name,) in rows)

    return run


def test_empty_filter_matches_everything(match):
    assert compile_filter(None) == ("1", [])
    assert compile_filter({}) == ("1", [])
    assert match({}) == ["a", "b", "c", "d"]


def test_equality(match):
    assert match({"lang": "tr"}) == ["a", "c"]
    assert match({"lang": {"eq": "tr"}}) == ["a", "c"]


def test_conditions_are_anded(match):
    assert match({"lang": "tr", "tag": "z"}) == ["c"]


def test_range_operators(match):
    assert match({"year": {"gte": 2021}}) == ["b", "c"]
    assert match({"year": {"gt": 2019, "lt": 2023}}) == ["b"]
    assert match({"year": {"lte": 2019}}) == ["a"]


def test_in_operator(match):
    assert match({"tag": {"in": ["x", "z"]}}) == ["a", "c"]
    assert match({"tag": {"in": []}}) == []


def test_not_equal_includes_documents_without_the_key(match):
    assert match({"tag": {"ne": "x"}}) == ["b", "c", "d"]


def test_none_matches_missing_keys(match):
    assert match({"year": None}) == ["d"]
    assert match({"year": {"ne": None}}) == ["a", "b", "c"]


def test_booleans(match):
    assert match({"draft": True}) == ["a"]
    assert match({"draft": False}) == ["b"]


def test_dotted_keys_reach_nested_objects(match):
    assert match({"author.name": "Ada"}) == ["a"]


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ({"": 1}, ValueError),
        ({'a"b': 1}, ValueError),
        ({"a..b": 1}, ValueError),
        ({"a": {"between": [1, 2]}}, ValueError),
        ({"a": {}}, ValueError),
        ({"a": [1, 2]}, TypeError),
        ({"a": {"in": "abc"}}, TypeError),
        ({"a": {"in": [[1]]}}, TypeError),
        ({"a": {"gt": {"x": 1}}}, TypeError),
    ],
)
def test_invalid_filters_are_rejected(bad, error):
    with pytest.raises(error):
        compile_filter(bad)
