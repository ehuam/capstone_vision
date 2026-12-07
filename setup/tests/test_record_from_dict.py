"""
from_dict for the optimize, compile and split records (pipekit.models.record_io.record_from_dict).

    round trip      X.from_dict(x.to_dict()) == x, also through JSON text
    schema          another schema, a missing schema or a bool schema is refused
    keys            an unknown key or a missing required key is refused; a missing tag loads as ""
    input           the dict passed in is not modified

Run from setup/:  python -m pytest tests/test_record_from_dict.py -q
"""
from __future__ import annotations

import json
from dataclasses import MISSING, fields
from typing import Any

import pytest

from pipekit.models.compile import COMPILE_RECORD_SCHEMA, CompileRecord
from pipekit.models.optimize import OPTIMIZE_RECORD_SCHEMA, OptimizeRecord
from pipekit.models.split_record import SPLIT_RECORD_SCHEMA, SplitRecord

CASES = [(OptimizeRecord, OPTIMIZE_RECORD_SCHEMA),
         (CompileRecord, COMPILE_RECORD_SCHEMA),
         (SplitRecord, SPLIT_RECORD_SCHEMA)]
IDS = [c.__name__ for c, _ in CASES]

# a JSON-like value per annotation (the modules use postponed annotations, so f.type is a string)
SAMPLE = {"int": 7, "float": 0.5, "bool": True, "str": "x", "dict": {"a": [1, 2]}, "list": [{"b": 1}],
          "Optional[float]": 0.61, "Optional[int]": 3}


def sample_dict(cls, schema: int) -> dict[str, Any]:
    d = {}
    for f in fields(cls):
        if f.name == "schema":
            d[f.name] = schema
        elif f.type in SAMPLE:
            d[f.name] = SAMPLE[f.type]
        else:
            raise AssertionError(f"{cls.__name__}.{f.name}: add a sample for type {f.type!r}")
    return d


@pytest.mark.parametrize("cls,schema", CASES, ids=IDS)
def test_round_trip(cls, schema):
    d = sample_dict(cls, schema)
    rec = cls.from_dict(d)
    assert rec.to_dict() == d
    assert cls.from_dict(rec.to_dict()) == rec
    assert cls.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec


@pytest.mark.parametrize("cls,schema", CASES, ids=IDS)
@pytest.mark.parametrize("bad", ["other", "missing", "bool", "string"])
def test_schema_refused(cls, schema, bad):
    d = sample_dict(cls, schema)
    if bad == "missing":
        del d["schema"]
    else:
        d["schema"] = {"other": schema + 1, "bool": bool(schema), "string": str(schema)}[bad]
    with pytest.raises(ValueError, match="schema"):
        cls.from_dict(d)


@pytest.mark.parametrize("cls,schema", CASES, ids=IDS)
def test_unknown_key_refused(cls, schema):
    d = sample_dict(cls, schema) | {"surprise": 1}
    with pytest.raises(ValueError, match="unknown keys.*surprise"):
        cls.from_dict(d)


@pytest.mark.parametrize("cls,schema", CASES, ids=IDS)
def test_missing_required_key_refused(cls, schema):
    d = sample_dict(cls, schema)
    del d["record_key"]
    with pytest.raises(ValueError, match="missing keys.*record_key"):
        cls.from_dict(d)


@pytest.mark.parametrize("cls,schema", CASES[:2], ids=IDS[:2])
def test_missing_tag_defaults(cls, schema):
    """records written before tag existed (three RTM optimize records on VM 102) still load"""
    tag = next(f for f in fields(cls) if f.name == "tag")
    assert tag.default is not MISSING
    d = sample_dict(cls, schema)
    del d["tag"]
    assert cls.from_dict(d).tag == tag.default


@pytest.mark.parametrize("cls,schema", CASES, ids=IDS)
def test_input_not_modified(cls, schema):
    d = sample_dict(cls, schema)
    before = json.dumps(d, sort_keys=True)
    cls.from_dict(d)
    assert json.dumps(d, sort_keys=True) == before


def test_not_a_mapping_refused():
    with pytest.raises(ValueError, match="JSON object"):
        OptimizeRecord.from_dict([1, 2, 3])
