"""Bounded, deterministic recipe execution; no model text is executable code."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import operator
import re

MAX_CANDIDATE_BYTES = 16_384
MAX_RECORDS = 256
MAX_FIELDS = 32
MAX_TABLES = 8
MAX_STRING = 4096
MAX_INTEGER = 2**53 - 1
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_COMPARE = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
            "le": operator.le, "gt": operator.gt, "ge": operator.ge}

RECIPE_GRAMMAR = '''rlx-recipe/1 grammar: return ONE JSON array of 0..16 operation objects,
not Python, SQL, expressions, or a wrapper object. Maximum response 16384 UTF-8 bytes.
Optionally surround the entire array with one ```json markdown fence.
Each object has exactly the keys shown; no extra keys or filesystem paths:
{"op":"project","keys":["field",...]}
{"op":"rename","key":"old","output_key":"new"}
{"op":"cast","key":"field","type":"int"|"float"|"string"}
{"op":"filter","key":"field","cmp":"eq"|"ne"|"lt"|"le"|"gt"|"ge","value":SCALAR}
{"op":"sort","keys":["field",...],"descending":true|false}
{"op":"dedupe","keys":["field",...]}
{"op":"aggregate","group_by":["field",...],"reducer":"sum"|"min"|"max","key":"numeric_field","output_key":"new"}
{"op":"aggregate","group_by":["field",...],"reducer":"count","output_key":"new"}
{"op":"lookup","table":"reference_name","keys":["key_field",...],"value_key":"source_field","output_key":"new","default":SCALAR}
{"op":"subtract","left":"left_integer","right":"right_integer","output_key":"new"}
SCALAR is null, boolean, finite number or a string of at most 4096 characters.
Fields are flat identifiers [A-Za-z_][A-Za-z0-9_]{0,63}, not starting _axi_.
Key lists are unique, at most 32 fields and nonempty except group_by may be [].
Operations run left-to-right. Missing keys and rename/output collisions fail.
project retains only listed fields. rename preserves all other fields (same name is allowed).
cast changes only that field; int requires an exact integral value, not truncation;
int values must fit +/-9007199254740991; numeric casts reject booleans and null.
Numeric text uses decimal notation, no whitespace. string leaves strings unchanged,
and uses JSON scalar spelling for other values. filter retains matching rows;
equality distinguishes booleans from numbers; ordered comparisons require numbers
or two strings. sort is stable lexicographic by listed keys, all ascending or all
descending, with homogeneous sortable types (numbers or strings) per key.
dedupe keeps the FIRST row per key tuple, preserving order and distinguishing types.
aggregate groups by exact typed key tuples, in first-seen group order; it emits only
group keys plus output_key, which cannot collide. sum/min/max require numbers;
count counts rows. Empty input produces [] even with group_by=[].
lookup uses a named reference table and exact typed composite keys in keys order:
booleans, integers, floats, strings and null are distinct identity types. The entire
reference table must contain every key and value_key, with unique identities,
even when input is empty. Missing matches use the required SCALAR default.
lookup preserves all input rows, their order and fields, adding only output_key;
output_key must not already exist. Reference tables are data, never code or paths.
At most 8 tables are available per case; table names follow the field identifier
rules and each table follows the same record, field and scalar limits as input.
subtract adds output_key = left - right to each row, preserving order and fields.
Both operands and the result must be integers within +/-9007199254740991:
no booleans, floats, strings, null or coercion. Existing output_key fields fail.
Outputs have at most 256 records and 32 fields per record; all values remain finite.
The verifier checks exact typed records and row order on public and private cases.
Only acceptance feedback, never hidden inputs/expected values, is disclosed.'''


class _Invalid(ValueError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(value):
    return "sha256:" + hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _Invalid("Duplicate JSON object keys are forbidden.")
        result[key] = value
    return result


def _constant(_):
    raise _Invalid("Nonfinite JSON numbers are forbidden.")


def _strict_json(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)


def _key(value):
    if not isinstance(value, str) or not _KEY.fullmatch(value) or value.startswith("_axi_"):
        raise _Invalid("Use flat field identifiers, never paths or expressions.")


def _keys(value, empty=False):
    if not isinstance(value, list) or not (0 if empty else 1) <= len(value) <= MAX_FIELDS:
        raise _Invalid("Invalid field list size.")
    for key in value:
        _key(key)
    if len(set(value)) != len(value):
        raise _Invalid("Field lists must be unique.")


def _scalar(value):
    if value is None or type(value) is bool:
        return
    if type(value) is str and len(value) <= MAX_STRING:
        value.encode("utf-8")
        return
    if type(value) is int and abs(value) <= MAX_INTEGER:
        return
    if type(value) is float and math.isfinite(value):
        return
    raise _Invalid("Values must be bounded JSON scalars and finite safe numbers.")


def _records(rows):
    if not isinstance(rows, list) or len(rows) > MAX_RECORDS:
        raise _Invalid("Record count exceeds the bounded record grammar.")
    for row in rows:
        if not isinstance(row, dict) or not 1 <= len(row) <= MAX_FIELDS:
            raise _Invalid("Records must be nonempty bounded flat objects.")
        for key, value in row.items():
            _key(key)
            _scalar(value)


def _tables(tables):
    if not isinstance(tables, dict) or len(tables) > MAX_TABLES:
        raise _Invalid("Reference tables must be a bounded object of named record lists.")
    for name, rows in tables.items():
        _key(name)
        _records(rows)


def _parse(candidate):
    if not isinstance(candidate, str) or len(candidate) > MAX_CANDIDATE_BYTES:
        raise _Invalid("Recipe exceeds the response byte limit.")
    if len(candidate.encode("utf-8")) > MAX_CANDIDATE_BYTES:
        raise _Invalid("Recipe exceeds the response byte limit.")
    text = candidate.strip(" \t\r\n")
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?[ \t\r]*\n(.*?)\n```", text, flags=re.DOTALL)
        if match is None:
            raise _Invalid("Only a single JSON markdown fence is allowed.")
        text = match.group(1)
    recipe = _strict_json(text)
    if not isinstance(recipe, list) or len(recipe) > 16:
        raise _Invalid("Recipe must be a JSON array of at most sixteen operations.")
    schemas = {"project": {"op", "keys"}, "rename": {"op", "key", "output_key"},
               "cast": {"op", "key", "type"}, "filter": {"op", "key", "cmp", "value"},
               "sort": {"op", "keys", "descending"}, "dedupe": {"op", "keys"},
               "aggregate": {"op", "group_by", "reducer", "output_key"},
               "lookup": {"op", "table", "keys", "value_key", "output_key", "default"},
               "subtract": {"op", "left", "right", "output_key"}}
    for item in recipe:
        if not isinstance(item, dict) or not isinstance(item.get("op"), str) or item["op"] not in schemas:
            raise _Invalid("Unknown operation; use only the documented recipe grammar.")
        op = item["op"]
        required = schemas[op]
        if op == "aggregate" and item.get("reducer") != "count":
            required = required | {"key"}
        if set(item) != required:
            raise _Invalid("Operation keys do not match the exact grammar.")
        for name in ("key", "output_key", "table", "value_key", "left", "right"):
            if name in item:
                _key(item[name])
        if "keys" in item:
            _keys(item["keys"])
        if op == "aggregate":
            _keys(item["group_by"], empty=True)
            if item["reducer"] not in ("sum", "count", "min", "max"):
                raise _Invalid("Unknown aggregate reducer.")
            if item["output_key"] in item["group_by"]:
                raise _Invalid("Aggregate output collides with a group key.")
        if op == "cast" and item["type"] not in ("int", "float", "string"):
            raise _Invalid("Unknown cast type.")
        if op == "filter":
            if not isinstance(item["cmp"], str) or item["cmp"] not in _COMPARE:
                raise _Invalid("Unknown filter comparison.")
            _scalar(item["value"])
        if op == "lookup":
            _scalar(item["default"])
        if op == "sort" and type(item["descending"]) is not bool:
            raise _Invalid("descending must be a JSON boolean.")
    return recipe


def _number(value):
    if type(value) not in (int, float):
        raise _Invalid("Operation requires a numeric field.")
    return value


def _cast(value, target):
    if target == "string":
        return value if isinstance(value, str) else _canonical(value)
    if type(value) not in (int, float, str):
        raise _Invalid("Numeric casts require numbers or decimal text.")
    if isinstance(value, str):
        pattern = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
        if not re.fullmatch(pattern, value):
            raise _Invalid("Numeric text is not in the required decimal format.")
    if target == "int":
        if isinstance(value, str):
            try:
                exact = Decimal(value)
            except InvalidOperation as exc:
                raise _Invalid("Invalid decimal text.") from exc
            if not exact.is_finite() or exact > MAX_INTEGER or exact < -MAX_INTEGER:
                raise _Invalid("Integer cast is outside the safe range.")
            if exact != exact.to_integral_value():
                raise _Invalid("Integer casts cannot truncate a fractional value.")
            result = int(exact)
        else:
            if type(value) is float and not value.is_integer():
                raise _Invalid("Integer casts cannot truncate a fractional value.")
            result = int(value)
    else:
        result = float(value)
    _scalar(result)
    return result


def _matches(value, comparison, target):
    numeric = type(value) in (int, float) and type(target) in (int, float)
    if comparison in ("eq", "ne"):
        equal = (numeric or type(value) is type(target)) and value == target
        return equal if comparison == "eq" else not equal
    if not numeric and not (type(value) is str and type(target) is str):
        raise _Invalid("Ordered comparison requires matching sortable field types.")
    return _COMPARE[comparison](value, target)


_NO_TABLES = object()


def _execute(recipe, rows, tables=_NO_TABLES):
    _records(rows)
    tables = {} if tables is _NO_TABLES else tables
    _tables(tables)
    for item in recipe:
        op = item["op"]
        if op == "project":
            rows = [{key: row[key] for key in item["keys"]} for row in rows]
        elif op == "rename":
            key, output = item["key"], item["output_key"]
            renamed = []
            for row in rows:
                if key not in row or (key != output and output in row):
                    raise _Invalid("Rename requires an existing key and no output collision.")
                renamed.append({(output if name == key else name): value for name, value in row.items()})
            rows = renamed
        elif op == "cast":
            rows = [dict(row, **{item["key"]: _cast(row[item["key"]], item["type"])}) for row in rows]
        elif op == "filter":
            rows = [row for row in rows if _matches(row[item["key"]], item["cmp"], item["value"])]
        elif op == "sort":
            for key in item["keys"]:
                kinds = {"number" if type(row[key]) in (int, float) else type(row[key]).__name__ for row in rows}
                if not kinds <= {"number", "str"} or len(kinds) > 1:
                    raise _Invalid("Sorting requires homogeneous numeric or string fields.")
            rows = sorted(rows, key=lambda row: tuple(row[key] for key in item["keys"]), reverse=item["descending"])
        elif op == "dedupe":
            seen, unique = set(), []
            for row in rows:
                token = _canonical([row[key] for key in item["keys"]])
                if token not in seen:
                    unique.append(row)
                    seen.add(token)
            rows = unique
        elif op == "lookup":
            index = {}
            keys, output = item["keys"], item["output_key"]
            for reference in tables[item["table"]]:
                token = _canonical([reference[key] for key in keys])
                if token in index:
                    raise _Invalid("Lookup reference identities must be unique.")
                index[token] = reference[item["value_key"]]
            joined = []
            for row in rows:
                if output in row:
                    raise _Invalid("Lookup output collides with an existing field.")
                token = _canonical([row[key] for key in keys])
                joined.append(dict(row, **{output: index.get(token, item["default"])}))
            rows = joined
        elif op == "subtract":
            subtracted = []
            output = item["output_key"]
            for row in rows:
                if output in row:
                    raise _Invalid("Subtract output collides with an existing field.")
                left, right = row[item["left"]], row[item["right"]]
                if type(left) is not int or type(right) is not int:
                    raise _Invalid("Subtraction requires bounded integer fields without coercion.")
                value = left - right
                _scalar(value)
                subtracted.append(dict(row, **{output: value}))
            rows = subtracted
        elif op == "aggregate":
            groups = {}
            output, reducer = item["output_key"], item["reducer"]
            for row in rows:
                group = {key: row[key] for key in item["group_by"]}
                token = _canonical(group)
                value = 1 if reducer == "count" else _number(row[item["key"]])
                if token not in groups:
                    groups[token] = dict(group, **{output: value})
                elif reducer in ("sum", "count"):
                    groups[token][output] += value
                elif reducer == "min":
                    groups[token][output] = min(groups[token][output], value)
                else:
                    groups[token][output] = max(groups[token][output], value)
                _scalar(groups[token][output])
            rows = list(groups.values())
        _records(rows)
    return rows


def verify_recipe(stage: dict, candidate: str, previous: object = None) -> dict:
    """Compare deterministic execution with independent, private fixture answers.

    Only public records enter the accepted artifact. Later stages bind their public
    execution to the exact predecessor; their hidden cases independently propagate
    the same preceding semantics without exposing hidden rows to the model.
    """
    def result(status, feedback, artifact=None):
        return {"accepted": status == "accepted", "status": status, "feedback": feedback[:256],
                "artifact": artifact, "artifact_digest": _digest(artifact) if artifact is not None else None}

    try:
        recipe = _parse(candidate)
        fixture = stage["_fixture"]
        expected_previous = fixture["previous"]
        if expected_previous is None:
            if previous is not None:
                raise _Invalid("First stage must not receive a previous artifact.")
            rows = fixture["input"]
        else:
            # Bound untrusted previous data before serializing it for comparison.
            if not isinstance(previous, dict) or set(previous) != {"schema", "stage_id", "records"}:
                raise _Invalid("This stage requires its previous accepted artifact.")
            _records(previous["records"])
            if previous["schema"] != "rlx-recipe-artifact/1" or previous["stage_id"] != expected_previous["stage_id"]:
                raise _Invalid("Previous artifact belongs to a different stage.")
            if _canonical(previous) != _canonical(expected_previous):
                raise _Invalid("Previous artifact does not match the accepted dependency.")
            rows = previous["records"]
        output = _execute(recipe, rows, fixture.get("tables", {}))
        if _canonical(output) != _canonical(fixture["expected"]):
            return result("rejected", "Output violates the requested transformation, types, or ordering. Recheck the requirements.")
        for case in fixture["cases"]:
            if _canonical(_execute(recipe, case["input"], case.get("tables", {}))) != _canonical(case["expected"]):
                return result("rejected", "Recipe does not generalize to held-out cases. Recheck boundaries, duplicates, and ordering.")
        artifact = {"schema": "rlx-recipe-artifact/1", "stage_id": stage["id"], "records": output}
        # Isolate accepted artifacts even when an identity/filter recipe reused rows.
        return result("accepted", "Transformation accepted on all verifier cases.", _strict_json(_canonical(artifact)))
    except _Invalid as exc:
        return result("invalid", str(exc))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return result("invalid", "Malformed JSON or an operation incompatible with the required fields and value types.")
