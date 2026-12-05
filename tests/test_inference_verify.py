import copy
import json

import pytest

from rlx.inference.tasks import builtin_tasks
from rlx.inference.verify import verify_recipe


def stage_for(rows, expected):
    return {"id": "check", "_fixture": {"input": rows, "expected": expected,
            "cases": [{"input": rows, "expected": expected}], "previous": None}}


def test_semantics_not_just_schema():
    stage = stage_for([{"x": "2"}, {"x": "11"}], [{"x": 2}, {"x": 11}])
    assert verify_recipe(stage, '[]')["status"] == "rejected"
    result = verify_recipe(stage, '[{"op":"cast","key":"x","type":"int"}]')
    assert result["accepted"]
    assert result["artifact"]["records"] == [{"x": 2}, {"x": 11}]
    assert result["artifact_digest"].startswith("sha256:")


@pytest.mark.parametrize("candidate", [
    json.dumps([{"op": "exec", "code": '__import__("os").system("true")'}]),
    '[{"op":"project","keys":["../../secret"]}]',
    '[{"op":"project","keys":["x"],"path":"/tmp/stolen"}]',
    '[{"op":"filter","key":"x","cmp":"eq","value":NaN}]',
    '[{"op":"filter","key":"x","cmp":"eq","value":1e999}]',
    '[{"op":"project","op":"dedupe","keys":["x"]}]',
    '[{"op":"sort","keys":["x"],"descending":1}]',
    '[{"op":"cast","key":"x","type":"python"}]',
    '[] trailing', '```python\n[]\n```', '{"operations":[]}',
    '[' * 2000 + ']' * 2000, ' ' * 16385,
    json.dumps([{"op": "project", "keys": ["x"]}] * 17),
    '\u00a0[]\u00a0', '\v[]\v', '```json\v\n[]\n```',
])
def test_invalid_recipes_never_execute(candidate):
    result = verify_recipe(stage_for([{"x": 1}], [{"x": 1}]), candidate)
    assert result["status"] == "invalid"
    assert not result["accepted"]
    assert result["artifact"] is result["artifact_digest"] is None
    assert len(result["feedback"]) <= 256


def test_hidden_case_rejects_public_example_overfit_without_disclosure():
    stage = stage_for([{"x": 5}], [{"x": 5}])
    stage["_fixture"]["cases"] = [{"input": [{"x": 9997}], "expected": [{"x": 9997}]}]
    result = verify_recipe(stage, '[{"op":"filter","key":"x","cmp":"eq","value":5}]')
    assert result["status"] == "rejected"
    assert "9997" not in result["feedback"]
    assert "5" not in result["feedback"]


def test_dependencies_require_unmodified_predecessor_and_do_not_mutate_it():
    task = builtin_tasks()[0]
    stage = task["stages"][1]
    previous = copy.deepcopy(stage["_fixture"]["previous"])
    assert verify_recipe(stage, '[]')["status"] == "invalid"
    before = copy.deepcopy(previous)
    result = verify_recipe(stage, json.dumps(stage["_fixture"]["reference_recipe"]), previous)
    assert result["accepted"]
    assert previous == before
    previous["records"][0][next(iter(previous["records"][0]))] = "tampered"
    assert verify_recipe(stage, '[]', previous)["status"] == "invalid"


def test_exact_types_and_finite_intermediate_results():
    assert not verify_recipe(stage_for([{"x": True}], [{"x": 1}]), '[]')["accepted"]
    stage = stage_for([{"x": 1e308}, {"x": 1e308}], [])
    result = verify_recipe(stage, '[{"op":"aggregate","group_by":[],"key":"x","reducer":"sum","output_key":"total"}]')
    assert result["status"] == "invalid"
    assert not verify_recipe(stage_for([{"x": "1.5"}], []), '[{"op":"cast","key":"x","type":"int"}]')["accepted"]


def test_markdown_fence_and_all_deterministic_operations():
    rows = [{"id": "b", "n": "2", "extra": 0}, {"id": "a", "n": "3", "extra": 0},
            {"id": "b", "n": "2", "extra": 1}, {"id": "a", "n": "-1", "extra": 0}]
    recipe = [{"op": "project", "keys": ["id", "n"]},
              {"op": "rename", "key": "n", "output_key": "value"},
              {"op": "cast", "key": "value", "type": "int"},
              {"op": "filter", "key": "value", "cmp": "ge", "value": 0},
              {"op": "dedupe", "keys": ["id", "value"]},
              {"op": "aggregate", "group_by": ["id"], "key": "value", "reducer": "sum", "output_key": "total"},
              {"op": "sort", "keys": ["id"], "descending": False}]
    result = verify_recipe(stage_for(rows, [{"id": "a", "total": 3}, {"id": "b", "total": 2}]),
                           '```json\n' + json.dumps(recipe) + '\n```')
    assert result["accepted"]


@pytest.mark.parametrize("reducer, expected", [("count", 3), ("min", 2), ("max", 7)])
def test_aggregate_reducers(reducer, expected):
    operation = {"op": "aggregate", "group_by": [], "reducer": reducer, "output_key": "value"}
    if reducer != "count":
        operation["key"] = "x"
    assert verify_recipe(stage_for([{"x": 2}, {"x": 7}, {"x": 3}], [{"value": expected}]), json.dumps([operation]))["accepted"]


def test_oversized_records_and_missing_fields_fail_closed():
    result = verify_recipe(stage_for([{"x": "a" * 5000}], []), '[]')
    assert result["status"] == "invalid"
    result = verify_recipe(stage_for([{"x": 1}], []), '[{"op":"rename","key":"missing","output_key":"y"}]')
    assert result["status"] == "invalid"


@pytest.mark.parametrize("text", ["2.0", "2e0", "0.2e1", "9007199254740991.0"])
def test_integral_decimal_text_cast_is_exact(text):
    from decimal import Decimal
    stage = stage_for([{"x": text}], [{"x": int(Decimal(text))}])
    assert verify_recipe(stage, '[{"op":"cast","key":"x","type":"int"}]')["accepted"]


@pytest.mark.parametrize("text", ["2.00000000000000001", "9007199254740992.0", "1e999999999", "1e-999999999"])
def test_fractional_and_huge_decimal_text_rejected(text):
    assert not verify_recipe(stage_for([{"x": text}], []), '[{"op":"cast","key":"x","type":"int"}]')["accepted"]


def test_oversize_rejected_before_encoding():
    class NeverEncode(str):
        def encode(self, *args, **kwargs):
            raise AssertionError("oversized input was encoded")
    assert verify_recipe(stage_for([], []), NeverEncode(" " * 16385))["status"] == "invalid"
