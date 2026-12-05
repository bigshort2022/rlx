"""Business gold programs are test-only; fixtures use independent Python oracles."""

from copy import deepcopy
import json
import random

import pytest

from rlx.inference.business_tasks import business_tasks
from rlx.inference.controller import validate_tasks
from rlx.inference.prompts import PROMPT_TEMPLATE, build_messages
from rlx.inference.verify import verify_recipe


def _contract(stage):
    return json.loads(stage["prompt"].split("Current-stage contract: ", 1)[1].split("\n", 1)[0])


def _gold(task):
    """Translate the public, explicit business policy into test-only recipes."""
    policy = _contract(task["stages"][0])["parameters"]
    if "-collections-" in task["id"]:
        return [
            [{"op": "project", "keys": ["invoice_id", "customer", "currency", "invoice_cents", "due_day", "status"]}],
            [{"op": "cast", "key": "invoice_cents", "type": "int"},
             {"op": "cast", "key": "due_day", "type": "int"}],
            [{"op": "filter", "key": "status", "cmp": "eq", "value": "issued"}],
            [{"op": "dedupe", "keys": ["invoice_id", "currency"]}],
            [{"op": "lookup", "table": "payments", "keys": ["invoice_id", "currency"],
              "value_key": "paid_cents", "output_key": "paid_cents", "default": 0}],
            [{"op": "subtract", "left": "invoice_cents", "right": "paid_cents", "output_key": "outstanding_cents"}],
            [{"op": "filter", "key": "due_day", "cmp": "le" if policy["due_inclusive"] else "lt", "value": policy["cutoff_day"]}],
            [{"op": "filter", "key": "outstanding_cents", "cmp": "gt", "value": 0}],
            [{"op": "project", "keys": ["customer", "currency", "outstanding_cents"]}],
            [{"op": "aggregate", "group_by": ["customer", "currency"], "key": "outstanding_cents", "reducer": "sum", "output_key": "exposure_cents"}],
            [{"op": "sort", "keys": ["customer", "currency"], "descending": False},
             {"op": "sort", "keys": ["exposure_cents"], "descending": policy["descending"]}],
        ]
    dedupe = [{"op": "dedupe", "keys": ["event_id"]}]
    if policy["latest_revision"]:
        dedupe.insert(0, {"op": "sort", "keys": ["revision"], "descending": True})
    return [
        [{"op": "project", "keys": ["event_id", "team", "tier", "opened_s", "responded_s", "status", "revision"]}],
        [{"op": "cast", "key": key, "type": "int"} for key in ("opened_s", "responded_s", "revision")],
        dedupe,
        [{"op": "filter", "key": "status", "cmp": "eq", "value": "completed"}],
        [{"op": "lookup", "table": "tiers", "keys": ["tier"], "value_key": "limit_seconds",
          "output_key": "limit_seconds", "default": policy["default_limit_seconds"]}],
        [{"op": "subtract", "left": "responded_s", "right": "opened_s", "output_key": "delay_seconds"}],
        [{"op": "filter", "key": "delay_seconds", "cmp": "ge", "value": 0}],
        [{"op": "subtract", "left": "delay_seconds", "right": "limit_seconds", "output_key": "excess_seconds"}],
        [{"op": "filter", "key": "excess_seconds", "cmp": "gt", "value": 0}],
        [{"op": "project", "keys": ["team", "tier", "excess_seconds"]}],
        [{"op": "aggregate", "group_by": ["team", "tier"], "reducer": "count", "output_key": "breach_count"}],
        [{"op": "sort", "keys": ["team", "tier"], "descending": False},
         {"op": "sort", "keys": ["breach_count"], "descending": policy["descending"]}],
    ]


@pytest.mark.parametrize("seed", [0, 73, 2**64 - 1])
def test_generator_is_deterministic_bounded_and_does_not_change_global_rng(seed):
    before = random.getstate()
    tasks = business_tasks(seed=seed, variants=4)
    assert random.getstate() == before
    assert tasks == business_tasks(seed=seed, variants=4)
    assert validate_tasks(tasks) == tasks
    assert len(tasks) == 16
    assert len({task["id"] for task in tasks}) == 16
    assert all(task["horizon"] == "long" for task in tasks)
    assert all(len(task["stages"]) == (11 if "-collections-" in task["id"] else 12) for task in tasks)
    assert len(json.dumps(tasks).encode()) < 4 * 1024 * 1024
    assert all(len(json.dumps(task).encode()) < 256 * 1024 for task in tasks)


@pytest.mark.parametrize("kwargs", [
    {"seed": -1}, {"seed": 2**64}, {"seed": True}, {"seed": 1.0},
    {"variants": 0}, {"variants": 5}, {"variants": True}, {"variants": 1.0},
])
def test_generator_rejects_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        business_tasks(**kwargs)


def test_default_and_paired_variants_have_disjoint_semantic_policies():
    tasks = business_tasks()
    assert [task["split"] for task in tasks] == ["train", "train", "test", "test"]
    assert len([task for task in business_tasks(variants=2) if task["split"] == "test"]) == 4
    for domain in ("collections", "sla"):
        paired = [task for task in business_tasks(variants=2) if f"-{domain}-" in task["id"]]
        policies = [_contract(task["stages"][0])["parameters"] for task in paired]
        assert len({json.dumps(policy, sort_keys=True) for policy in policies}) == 4
        assert policies[0]["descending"] != policies[2]["descending"]
        boundary_key = "due_inclusive" if domain == "collections" else "latest_revision"
        assert policies[0][boundary_key] != policies[2][boundary_key]
    mutated = business_tasks()
    mutated[0]["stages"][0]["_fixture"]["input"][0]["invoice_cents"] = "bad"
    assert tasks == business_tasks()


@pytest.mark.parametrize("seed", [0, 73])
def test_complete_gold_chains_pass_real_verifier_and_bind_every_dependency(seed):
    for task in business_tasks(seed=seed, variants=2):
        previous = None
        for stage, recipe in zip(task["stages"], _gold(task), strict=True):
            fixture = stage["_fixture"]
            snapshot = deepcopy(stage)
            assert fixture["previous"] == previous
            if previous is not None:
                assert fixture["input"] == previous["records"]
                assert not verify_recipe(stage, json.dumps(recipe), None)["accepted"]
            result = verify_recipe(stage, json.dumps(recipe), previous)
            assert result["accepted"], (task["id"], stage["id"], result)
            assert stage == snapshot
            assert result["artifact"]["records"] == fixture["expected"]
            previous = result["artifact"]
            # A stage must do real work on at least one public/private case.
            assert any(case["input"] != case["expected"] for case in [fixture, *fixture["cases"]])


def test_prompts_expose_only_public_tables_and_never_gold_programs_or_private_cases():
    for task in business_tasks():
        for stage in task["stages"]:
            fixture = stage["_fixture"]
            assert "reference_recipe" not in fixture
            assert "tables" in fixture
            assert all("tables" in case for case in fixture["cases"])
            rendered = json.dumps(build_messages(stage))
            assert "private_" not in rendered
            assert "expected" not in _contract(stage)
            assert PROMPT_TEMPLATE["grammar"] in stage["prompt"]
            contract = _contract(stage)
            if fixture["tables"]:
                assert contract["reference_tables"] == fixture["tables"]
                assert contract["reference_schema"]
            else:
                assert "reference_tables" not in contract


def _final_from_source(task, case_index=None):
    """End-to-end business oracle, independent of stage oracle decomposition."""
    fixture = task["stages"][0]["_fixture"]
    lookup_fixture = task["stages"][4]["_fixture"]
    source = fixture if case_index is None else fixture["cases"][case_index]
    lookup = lookup_fixture if case_index is None else lookup_fixture["cases"][case_index]
    policy = _contract(task["stages"][0])["parameters"]
    totals, seen = {}, set()
    if "-collections-" in task["id"]:
        paid = {(row["invoice_id"], row["currency"]): row["paid_cents"] for row in lookup["tables"]["payments"]}
        for row in source["input"]:
            identity = (row["invoice_id"], row["currency"])
            if row["status"] != "issued" or identity in seen:
                continue
            seen.add(identity)
            due = int(row["due_day"])
            overdue = due <= policy["cutoff_day"] if policy["due_inclusive"] else due < policy["cutoff_day"]
            balance = int(row["invoice_cents"]) - paid.get(identity, 0)
            if overdue and balance > 0:
                key = (row["customer"], row["currency"])
                totals[key] = totals.get(key, 0) + balance
        result = [{"customer": customer, "currency": currency, "exposure_cents": value}
                  for (customer, currency), value in sorted(totals.items())]
        metric = "exposure_cents"
    else:
        limits = {row["tier"]: row["limit_seconds"] for row in lookup["tables"]["tiers"]}
        rows = source["input"]
        if policy["latest_revision"]:
            rows = sorted(rows, key=lambda row: int(row["revision"]), reverse=True)
        for row in rows:
            if row["event_id"] in seen:
                continue
            seen.add(row["event_id"])
            delay = int(row["responded_s"]) - int(row["opened_s"])
            if row["status"] == "completed" and delay >= 0 and delay > limits.get(row["tier"], policy["default_limit_seconds"]):
                key = (row["team"], row["tier"])
                totals[key] = totals.get(key, 0) + 1
        result = [{"team": team, "tier": tier, "breach_count": value}
                  for (team, tier), value in sorted(totals.items())]
        metric = "breach_count"
    return sorted(result, key=lambda row: row[metric], reverse=policy["descending"])


def test_final_oracles_equal_independent_whole_business_calculation():
    for task in business_tasks(seed=81, variants=2):
        final = task["stages"][-1]["_fixture"]
        assert final["expected"] == _final_from_source(task)
        for index, case in enumerate(final["cases"]):
            assert case["expected"] == _final_from_source(task, index)
        assert any(case["input"] == [] for case in task["stages"][0]["_fixture"]["cases"])
        eligibility_index = 2 if "-collections-" in task["id"] else 3
        assert any(case["expected"] == [] and case["input"] for case in task["stages"][eligibility_index]["_fixture"]["cases"])


def test_plausible_wrong_business_programs_are_rejected():
    for task in business_tasks(variants=2):
        gold = _gold(task)
        if "-collections-" in task["id"]:
            bad_lookup = deepcopy(gold[4])
            bad_lookup[0]["keys"] = ["invoice_id"]  # Currency is part of identity.
            bad_due = deepcopy(gold[6])
            bad_due[0]["cmp"] = "lt" if bad_due[0]["cmp"] == "le" else "le"
            bad_positive = deepcopy(gold[7])
            bad_positive[0]["cmp"] = "ge"
            bad_balance = deepcopy(gold[5])
            bad_balance[0]["left"], bad_balance[0]["right"] = "paid_cents", "invoice_cents"
            bad_group = deepcopy(gold[9])
            bad_group[0]["group_by"] = ["customer"]
            counterexamples = [(3, [{"op": "dedupe", "keys": ["invoice_id"]}]),
                               (4, bad_lookup), (5, bad_balance), (6, bad_due),
                               (7, bad_positive), (9, bad_group)]
        else:
            bad_breach = deepcopy(gold[8])
            bad_breach[0]["cmp"] = "ge"
            bad_missing = deepcopy(gold[4])
            bad_missing[0]["default"] = 0
            bad_dedupe = [{"op": "sort", "keys": ["revision"], "descending": not _contract(task["stages"][0])["parameters"]["latest_revision"]},
                          {"op": "dedupe", "keys": ["event_id"]}]
            filter_before_dedupe = [{"op": "filter", "key": "status", "cmp": "eq", "value": "completed"}, *gold[2]]
            counterexamples = [(2, bad_dedupe), (2, filter_before_dedupe), (3, []),
                               (4, bad_missing), (6, []), (8, bad_breach)]
        bad_sort = deepcopy(gold[-1])
        bad_sort[-1]["descending"] = not bad_sort[-1]["descending"]
        bad_ties = deepcopy(gold[-1])
        bad_ties[0]["descending"] = True
        counterexamples.extend([(len(gold) - 1, []), (len(gold) - 1, bad_sort), (len(gold) - 1, bad_ties)])
        for index, recipe in counterexamples:
            stage = task["stages"][index]
            result = verify_recipe(stage, json.dumps(recipe), stage["_fixture"]["previous"])
            assert not result["accepted"], (task["id"], index, recipe)


@pytest.mark.parametrize("domain, failure", [
    ("collections", "status_allowlist"),
    ("sla", "status_allowlist"),
    ("collections", "extra_identity_field"),
    ("sla", "extra_identity_field"),
    ("collections", "missing_currency_tiebreak"),
    ("sla", "single_negative_sentinel"),
])
def test_private_cases_reject_semantically_incomplete_programs(domain, failure):
    for task in business_tasks(seed=1947, variants=4):
        if f"-{domain}-" not in task["id"]:
            continue
        gold = _gold(task)
        if failure == "status_allowlist":
            index = 2 if domain == "collections" else 3
            bad = [{"op": "filter", "key": "status", "cmp": "ne",
                    "value": "draft" if domain == "collections" else "cancelled"}]
        elif failure == "extra_identity_field":
            index = 3 if domain == "collections" else 2
            bad = deepcopy(gold[index])
            bad[-1]["keys"].append("customer" if domain == "collections" else "team")
        elif failure == "missing_currency_tiebreak":
            index = len(gold) - 1
            bad = deepcopy(gold[index])
            bad[0]["keys"] = ["customer"]
        else:
            index = 6
            bad = [{"op": "filter", "key": "delay_seconds", "cmp": "ne", "value": -1}]
        stage = task["stages"][index]
        previous = stage["_fixture"]["previous"]
        assert verify_recipe(stage, json.dumps(gold[index]), previous)["accepted"]
        result = verify_recipe(stage, json.dumps(bad), previous)
        assert result["status"] == "rejected", (task["id"], failure, result)


def test_synthetic_source_cases_cover_financial_and_sla_boundaries():
    for task in business_tasks(variants=2):
        policy = _contract(task["stages"][0])["parameters"]
        cases = task["stages"][0]["_fixture"]["cases"]
        assert cases[1]["input"] == list(reversed(cases[0]["input"]))
        if "-collections-" in task["id"]:
            balances = [row["outstanding_cents"] for row in task["stages"][5]["_fixture"]["cases"][0]["expected"]]
            assert {-1, 0, 1} <= set(balances)
            rows = cases[0]["input"]
            assert {policy["cutoff_day"] - 1, policy["cutoff_day"], policy["cutoff_day"] + 1} <= {int(row["due_day"]) for row in rows}
            assert any(int(row["invoice_cents"]) < 0 for row in rows)
            assert any(row["paid_cents"] < 0 for row in task["stages"][4]["_fixture"]["cases"][0]["tables"]["payments"])
            identities = [(row["invoice_id"], row["currency"]) for row in rows]
            assert len(set(identities)) < len(identities)
            assert len({identity[0] for identity in identities}) < len(set(identities))
        else:
            delays = [row["delay_seconds"] for row in task["stages"][5]["_fixture"]["cases"][0]["expected"]]
            excess = [row["excess_seconds"] for row in task["stages"][7]["_fixture"]["cases"][0]["expected"]]
            assert -1 in delays and 0 in delays
            assert {-1, 0, 1} <= set(excess)
            assert any(row["status"] == "cancelled" for row in cases[0]["input"])
