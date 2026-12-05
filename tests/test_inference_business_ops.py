import copy
import json

import pytest

from rlx.inference.verify import MAX_INTEGER, verify_recipe


LOOKUP = {"op": "lookup", "table": "payments", "keys": ["invoice_id", "currency"],
          "value_key": "paid_cents", "output_key": "paid_cents", "default": 0}
SUBTRACT = {"op": "subtract", "left": "invoice_cents", "right": "paid_cents",
            "output_key": "outstanding_cents"}


def stage_for(rows, expected, tables, cases=()):
    return {"id": "balances", "_fixture": {"input": rows, "expected": expected,
            "tables": tables, "cases": list(cases), "previous": None}}


def verdict(stage, recipe, previous=None):
    return verify_recipe(stage, json.dumps(recipe), previous)


def test_lookup_preserves_order_fields_and_typed_currency_identity():
    rows = [{"invoice_id": identity, "currency": currency, "invoice_cents": 100}
            for identity, currency in [(1, "USD"), (1, "EUR"), (True, "USD"),
                                       (1.0, "USD"), ("1", "USD"), (None, "USD"),
                                       (1, "USD")]]
    references = [{"invoice_id": identity, "currency": currency, "paid_cents": paid}
                  for identity, currency, paid in [(1, "EUR", 30), ("1", "USD", 50),
                                                   (None, "USD", 60), (1.0, "USD", 40),
                                                   (True, "USD", 20), (1, "USD", 10)]]
    expected = [dict(row, paid_cents=paid)
                for row, paid in zip(rows, [10, 30, 20, 40, 50, 60, 10])]
    stage = stage_for(rows, expected, {"payments": references})
    before = copy.deepcopy(stage)
    result = verdict(stage, [LOOKUP])
    assert result["accepted"]
    assert result["artifact"]["records"] == expected
    assert stage == before
    result["artifact"]["records"][0]["paid_cents"] = -1
    assert stage == before


def test_lookup_and_subtract_use_public_and_each_hidden_table_independently():
    row = {"invoice_id": "same", "currency": "USD", "invoice_cents": 100}
    def case(paid):
        return {"input": [dict(row)],
                "tables": {"payments": [{"invoice_id": "same", "currency": "USD",
                                          "paid_cents": paid}]},
                "expected": [dict(row, paid_cents=paid, outstanding_cents=100 - paid)]}
    public, hidden, another = case(20), case(-7007), case(150)
    stage = stage_for(public["input"], public["expected"], public["tables"], [hidden, another])
    before = copy.deepcopy(stage)
    result = verdict(stage, [LOOKUP, SUBTRACT])
    assert result["accepted"]
    assert result["artifact"]["records"] == public["expected"]
    assert stage == before
    hidden["expected"][0]["outstanding_cents"] = 100
    rejected = verdict(stage, [LOOKUP, SUBTRACT])
    assert rejected["status"] == "rejected"
    assert rejected["artifact"] is rejected["artifact_digest"] is None
    assert "7007" not in rejected["feedback"]


def test_hidden_case_cannot_fall_back_to_public_reference_tables():
    row = {"invoice_id": "a", "currency": "USD"}
    expected = [dict(row, paid_cents=7)]
    stage = stage_for([row], expected, {"payments": [dict(row, paid_cents=7)]},
                      [{"input": [row], "expected": expected}])
    assert verdict(stage, [LOOKUP])["status"] == "invalid"


@pytest.mark.parametrize("default", [None, False, -MAX_INTEGER, 1.5, "not paid"])
def test_missing_match_uses_exact_explicit_scalar_default(default):
    rows = [{"invoice_id": "a", "currency": "USD"}]
    references = [{"invoice_id": "a", "currency": "EUR", "paid_cents": 90}]
    stage = stage_for(rows, [dict(rows[0], paid_cents=default)], {"payments": references})
    assert verdict(stage, [dict(LOOKUP, default=default)])["accepted"]


@pytest.mark.parametrize("rows", [[], [{"invoice_id": "a", "currency": "USD"}]])
def test_empty_reference_table_preserves_primary_rows(rows):
    expected = [dict(row, paid_cents=0) for row in rows]
    assert verdict(stage_for(rows, expected, {"payments": []}), [LOOKUP])["accepted"]


@pytest.mark.parametrize("rows", [[], [{"invoice_id": "unmatched", "currency": "USD"}]])
@pytest.mark.parametrize("references", [
    [{"invoice_id": "a", "currency": "USD", "paid_cents": 1},
     {"invoice_id": "a", "currency": "USD", "paid_cents": 1}],
    [{"invoice_id": "a", "currency": "USD", "paid_cents": 1},
     {"invoice_id": "a", "currency": "USD", "paid_cents": 2}],
    [{"invoice_id": "a", "paid_cents": 1}],
    [{"invoice_id": "a", "currency": "USD"}],
    [{"invoice_id": "a", "currency": "USD", "paid_cents": []}],
])
def test_complete_reference_table_validated_even_without_matches(rows, references):
    stage = stage_for(rows, [], {"payments": references})
    assert verdict(stage, [LOOKUP])["status"] == "invalid"


def test_invalid_hidden_reference_table_rejects_empty_hidden_input():
    row = {"invoice_id": "private", "currency": "USD", "paid_cents": 1}
    stage = stage_for([], [], {"payments": []},
                      [{"input": [], "expected": [], "tables": {"payments": [row, dict(row)]}}])
    result = verdict(stage, [LOOKUP])
    assert result["status"] == "invalid"
    assert "private" not in result["feedback"]


@pytest.mark.parametrize("tables", [
    [], "payments", {"../payments": []}, {"_axi_payments": []}, {1: []},
    {"payments": {}}, {"payments": [{"id": 1}] * 257},
    {"payments": [{f"f{i}": i for i in range(33)}]},
    {"payments": [{"id": "x" * 4097}]}, {"payments": [{"id": MAX_INTEGER + 1}]},
    {"payments": [{"bad.key": 1}]}, {"payments": [{"id": float("inf")}]},
    {"payments": [{"id": {"nested": "value"}}]},
    {f"table{i}": [] for i in range(9)},
])
def test_named_tables_obey_existing_record_scalar_and_identifier_limits(tables):
    assert verdict(stage_for([], [], tables), [])["status"] == "invalid"


@pytest.mark.parametrize("location", ["public", "hidden"])
def test_explicit_null_tables_are_not_treated_as_absent(location):
    stage = stage_for([], [], {})
    if location == "public":
        stage["_fixture"]["tables"] = None
    else:
        stage["_fixture"]["cases"] = [{"input": [], "expected": [], "tables": None}]
    assert verdict(stage, [])["status"] == "invalid"


def test_absent_tables_remain_valid_for_legacy_recipe_fixtures():
    stage = stage_for([], [], {})
    del stage["_fixture"]["tables"]
    stage["_fixture"]["cases"] = [{"input": [], "expected": []}]
    assert verdict(stage, [])["accepted"]


def test_eight_named_tables_are_available_without_mutation():
    tables = {f"table{i}": [{"id": "a", "value": i}] for i in range(8)}
    recipe = [{"op": "lookup", "table": f"table{i}", "keys": ["id"],
               "value_key": "value", "output_key": f"value{i}", "default": -1}
              for i in range(8)]
    expected = [{"id": "a", **{f"value{i}": i for i in range(8)}}]
    stage = stage_for([{"id": "a"}], expected, tables)
    before = copy.deepcopy(stage)
    assert verdict(stage, recipe)["accepted"]
    assert stage == before


@pytest.mark.parametrize("recipe, row", [
    ([LOOKUP], {"invoice_id": "a", "currency": "USD", "paid_cents": 0}),
    ([dict(LOOKUP, output_key="invoice_id")], {"invoice_id": "a", "currency": "USD"}),
    ([SUBTRACT], {"invoice_cents": 1, "paid_cents": 0, "outstanding_cents": 1}),
    ([dict(SUBTRACT, output_key="invoice_cents")], {"invoice_cents": 1, "paid_cents": 0}),
])
def test_business_operations_reject_output_collisions(recipe, row):
    stage = stage_for([row], [], {"payments": []})
    before = copy.deepcopy(stage)
    assert verdict(stage, recipe)["status"] == "invalid"
    assert stage == before


@pytest.mark.parametrize("recipe", [[LOOKUP], [SUBTRACT]])
def test_added_output_cannot_exceed_record_field_limit(recipe):
    row = {"invoice_id": "a", "currency": "USD", "invoice_cents": 1}
    if recipe[0]["op"] == "subtract":
        row["paid_cents"] = 0
    row.update({f"extra{i}": i for i in range(32 - len(row))})
    assert verdict(stage_for([row], [], {"payments": []}), recipe)["status"] == "invalid"


@pytest.mark.parametrize("left, right, expected", [
    (MAX_INTEGER, 0, MAX_INTEGER), (-MAX_INTEGER, 0, -MAX_INTEGER),
    (MAX_INTEGER, MAX_INTEGER, 0), (-MAX_INTEGER, -MAX_INTEGER, 0),
    (10, -5, 15), (10, 15, -5), (0, 0, 0),
])
def test_subtract_exact_signed_safe_integers(left, right, expected):
    row = {"invoice_cents": left, "paid_cents": right, "currency": "USD"}
    stage = stage_for([row], [dict(row, outstanding_cents=expected)], {})
    before = copy.deepcopy(stage)
    result = verdict(stage, [SUBTRACT])
    assert result["accepted"]
    assert type(result["artifact"]["records"][0]["outstanding_cents"]) is int
    assert stage == before


@pytest.mark.parametrize("bad", [True, False, 1.0, 1.5, "1", None,
                                  MAX_INTEGER + 1, -MAX_INTEGER - 1])
@pytest.mark.parametrize("field", ["invoice_cents", "paid_cents"])
def test_subtract_rejects_coercion_and_unsafe_operands(bad, field):
    row = {"invoice_cents": 10, "paid_cents": 1, field: bad}
    assert verdict(stage_for([row], [], {}), [SUBTRACT])["status"] == "invalid"


@pytest.mark.parametrize("left, right", [(MAX_INTEGER, -1), (-MAX_INTEGER, 1)])
def test_subtract_rejects_overflow_before_later_projection(left, right):
    row = {"invoice_cents": left, "paid_cents": right}
    stage = stage_for([row], [{"invoice_cents": left}], {})
    assert verdict(stage, [SUBTRACT, {"op": "project", "keys": ["invoice_cents"]}])["status"] == "invalid"


def test_subtract_accepts_empty_input():
    assert verdict(stage_for([], [], {}), [SUBTRACT])["accepted"]


@pytest.mark.parametrize("recipe, row", [
    ([LOOKUP], {"invoice_id": "a"}),
    ([SUBTRACT], {"invoice_cents": 1}),
    ([SUBTRACT], {"paid_cents": 1}),
])
def test_business_operations_reject_missing_primary_fields(recipe, row):
    assert verdict(stage_for([row], [], {"payments": []}), recipe)["status"] == "invalid"


@pytest.mark.parametrize("operation", [LOOKUP, SUBTRACT])
def test_new_operations_require_exact_schema(operation):
    stage = stage_for([], [], {"payments": []})
    for field in operation:
        missing = {key: value for key, value in operation.items() if key != field}
        assert verdict(stage, [missing])["status"] == "invalid"
    assert verdict(stage, [dict(operation, expression="1 - 2")])["status"] == "invalid"


@pytest.mark.parametrize("field", ["table", "value_key", "output_key", "left", "right"])
@pytest.mark.parametrize("bad", [[], {}, ["invoice_id"], None, True, 1, "", "../x", "_axi_x"])
def test_new_field_identifiers_reject_malformed_and_unhashable_values(field, bad):
    operation = SUBTRACT if field in ("left", "right") else LOOKUP
    assert verdict(stage_for([], [], {"payments": []}),
                   [dict(operation, **{field: bad})])["status"] == "invalid"


@pytest.mark.parametrize("keys", [[], {}, "invoice_id", [None], [[]], [{}],
                                   ["invoice_id", "invoice_id"], [f"k{i}" for i in range(33)]])
def test_lookup_rejects_invalid_composite_key_lists(keys):
    assert verdict(stage_for([], [], {"payments": []}),
                   [dict(LOOKUP, keys=keys)])["status"] == "invalid"


@pytest.mark.parametrize("default", [[], {}, "x" * 4097, MAX_INTEGER + 1,
                                      float("inf"), float("nan"), "\ud800"])
def test_lookup_rejects_invalid_default_even_on_empty_input(default):
    assert verdict(stage_for([], [], {"payments": []}),
                   [dict(LOOKUP, default=default)])["status"] == "invalid"


def test_business_dependency_requires_exact_predecessor_without_mutation():
    row = {"invoice_id": "a", "currency": "USD", "invoice_cents": 100}
    previous = verdict(stage_for([row], [row], {}), [])["artifact"]
    stage = stage_for([{"ignored": "not the dependency"}],
                      [dict(row, paid_cents=25, outstanding_cents=75)],
                      {"payments": [{"invoice_id": "a", "currency": "USD", "paid_cents": 25}]})
    stage["id"] = "next"
    stage["_fixture"]["previous"] = copy.deepcopy(previous)
    before = copy.deepcopy((stage, previous))
    assert verdict(stage, [LOOKUP, SUBTRACT], previous)["accepted"]
    assert (stage, previous) == before
    assert verdict(stage, [LOOKUP, SUBTRACT])["status"] == "invalid"
    for tampered in [dict(previous, stage_id="other"),
                     dict(previous, records=[dict(row, invoice_cents=100.0)]),
                     dict(previous, records=[dict(row, currency="EUR")])]:
        assert verdict(stage, [LOOKUP, SUBTRACT], tampered)["status"] == "invalid"
