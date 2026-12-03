"""Metadata filters compiled to a SQL condition over a JSON column.

A filter is a mapping from a metadata key to either a scalar (equality) or a mapping of
operators::

    {"lang": "tr", "year": {"gte": 2020, "lt": 2024}, "tag": {"in": ["a", "b"]}}

Keys may be dotted to reach nested objects (``"author.name"``). All conditions are
combined with AND. Operators: ``eq``, ``ne``, ``gt``, ``gte``, ``lt``, ``lte``, ``in``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

Filter = Mapping[str, Any]

_COMPARISONS = {"eq": "IS", "ne": "IS NOT", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
_SCALARS = (str, int, float, bool, type(None))


def _json_path(key: str) -> str:
    parts = key.split(".")
    if not key or any(not part or '"' in part for part in parts):
        raise ValueError(f"invalid filter key: {key!r}")
    return "$" + "".join(f'."{part}"' for part in parts)


def _scalar(value: Any, key: str) -> Any:
    if not isinstance(value, _SCALARS):
        raise TypeError(f"filter value for {key!r} must be a scalar, got {type(value).__name__}")
    # JSON booleans come back from json_extract as 1 and 0.
    return int(value) if isinstance(value, bool) else value


def compile_filter(flt: Filter | None, column: str = "d.metadata") -> tuple[str, list[Any]]:
    """Return ``(condition, params)`` for use in a WHERE clause.

    An empty or missing filter yields ``("1", [])``, which matches everything.
    """
    if not flt:
        return "1", []
    clauses: list[str] = []
    params: list[Any] = []
    for key, spec in flt.items():
        path = _json_path(key)
        operators = spec if isinstance(spec, Mapping) else {"eq": spec}
        if not operators:
            raise ValueError(f"empty operator mapping for {key!r}")
        for name, value in operators.items():
            expression = f"json_extract({column}, ?)"
            if name == "in":
                if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
                    raise TypeError(f"'in' for {key!r} needs a list of scalars")
                values = [_scalar(item, key) for item in value]
                if not values:
                    clauses.append("0")
                    continue
                clauses.append(f"{expression} IN ({', '.join('?' * len(values))})")
                params.extend([path, *values])
            elif name in _COMPARISONS:
                clauses.append(f"{expression} {_COMPARISONS[name]} ?")
                params.extend([path, _scalar(value, key)])
            else:
                raise ValueError(f"unknown filter operator {name!r} for {key!r}")
    return " AND ".join(clauses), params
