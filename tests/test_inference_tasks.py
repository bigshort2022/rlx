import copy
import json
import pytest

from rlx.inference.tasks import builtin_tasks
from rlx.inference.verify import verify_recipe


@pytest.mark.parametrize("seed,variants", [(0, 1), (617, 2), (618, 2)])
def test_all_workflows_satisfy_independent_oracles_and_dependencies(seed, variants):
    tasks = builtin_tasks(seed=seed, variants=variants)
    assert len(tasks) == 8 * variants
    assert len({task["id"] for task in tasks}) == len(tasks)
    assert {(task["split"], task["horizon"]) for task in tasks} == {
        (split, horizon) for split in ("train", "test") for horizon in ("medium", "long")}
    for task in tasks:
        assert len(task["stages"]) == (3 if task["horizon"] == "medium" else 8)
        previous = None
        for stage in task["stages"]:
            result = verify_recipe(stage, json.dumps(stage["_fixture"]["reference_recipe"]), previous)
            assert result["accepted"], (task["id"], stage["id"], result)
            assert result["artifact"]["records"] == stage["_fixture"]["expected"]
            previous = result["artifact"]


def test_public_prompts_do_not_disclose_private_cases_or_answers():
    for task in builtin_tasks():
        for stage in task["stages"]:
            prompt = stage["prompt"]
            assert "rlx-recipe/1" in prompt
            assert "previous" in prompt.lower()
            assert "reference_recipe" not in prompt
            assert '"expected"' not in prompt
            for case in stage["_fixture"]["cases"]:
                if case["input"]:
                    assert json.dumps(case["input"], sort_keys=True) not in prompt
                for record in case["input"]:
                    for value in record.values():
                        if isinstance(value, str) and "private_" in value:
                            assert value not in prompt


def test_split_cases_disjoint_and_fresh_on_each_call():
    tasks = builtin_tasks()
    split_records = {split: set() for split in ("train", "test")}
    for task in tasks:
        for case in task["stages"][0]["_fixture"]["cases"]:
            for row in case["input"]:
                split_records[task["split"]].add(json.dumps(row, sort_keys=True))
    assert split_records["train"].isdisjoint(split_records["test"])
    clean = copy.deepcopy(tasks)
    tasks[0]["stages"][0]["_fixture"]["input"].clear()
    assert builtin_tasks() == clean


def test_hidden_cases_reject_correlated_wrong_transformations():
    for task in builtin_tasks():
        if task["horizon"] != "long":
            continue
        for index, wrong in (
            (4, [{"op": "filter", "key": "quantity", "cmp": "lt", "value": 99}]),
            (7, [{"op": "sort", "keys": ["total"], "descending": False}]),
        ):
            stage = task["stages"][index]
            assert not verify_recipe(stage, json.dumps(wrong), stage["_fixture"]["previous"])["accepted"]


@pytest.mark.parametrize("seed", [0, 617, 618])
def test_training_recipes_do_not_solve_heldout_workflows(seed):
    tasks = {task["id"]: task for task in builtin_tasks(seed=seed, variants=2)}
    for task in tasks.values():
        if task["split"] != "test":
            continue
        training = tasks[task["id"].replace("test-", "train-", 1)]
        previous = None
        rejected = False
        for stage, old in zip(task["stages"], training["stages"]):
            result = verify_recipe(stage, json.dumps(old["_fixture"]["reference_recipe"]), previous)
            if not result["accepted"]:
                rejected = True
                break
            previous = result["artifact"]
        assert rejected, task["id"]


def test_seed_replay_varies_data_and_transformation_parameters():
    tasks = builtin_tasks(seed=617, variants=2)
    assert tasks == builtin_tasks(seed=617, variants=2)
    other = builtin_tasks(seed=618, variants=2)
    assert [t["id"] for t in tasks] != [t["id"] for t in other]
    for left, right in zip(tasks, other):
        old = left["stages"][0]["_fixture"]
        new = right["stages"][0]["_fixture"]
        assert old["input"] != new["input"]
        assert old["cases"] != new["cases"]
        assert set(old["input"][0]) != set(new["input"][0])
        # Values, not merely IDs, must change in public AND private rows.
        def numeric_values(rows):
            return [v for row in rows for k, v in row.items() if k.endswith("_text")]
        assert numeric_values(old["input"]) != numeric_values(new["input"])
        for before, after in zip(old["cases"], new["cases"]):
            assert numeric_values(before["input"]) != numeric_values(after["input"])
    def parameters(dataset):
        return [(op["op"], op.get("value"), op.get("descending"))
                for task in dataset for stage in task["stages"]
                for op in stage["_fixture"]["reference_recipe"]
                if op["op"] in ("filter", "sort")]
    assert parameters(tasks) != parameters(other)


def test_dataset_order_and_serialized_bounds():
    from rlx.inference.data import _task_lines

    tasks = builtin_tasks(seed=2**64 - 1, variants=4)
    assert len(tasks) == 32
    assert [(t["split"], t["horizon"], t["id"].split("-")[1], t["id"].rsplit("-n", 1)[1])
            for t in tasks] == [
        (split, horizon, domain, str(variant))
        for split in ("train", "test") for horizon in ("medium", "long")
        for domain in ("billing", "support") for variant in range(4)]
    # Exercise the actual encoder and its stricter total source budget, not an
    # unrelated JSON serialization or the larger materialized-file read limit.
    encoded = _task_lines(tasks)
    assert len(encoded) <= 4 * 1024 * 1024
    assert max(map(len, encoded.splitlines())) < 256 * 1024
    assert [json.loads(line) for line in encoded.splitlines()] == tasks


@pytest.mark.parametrize("kwargs", [
    {"variants": 0}, {"variants": 5}, {"variants": 17}, {"variants": True}, {"variants": 1.5},
    {"seed": -1}, {"seed": 2**64}, {"seed": True}, {"seed": "617"},
])
def test_invalid_dataset_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        builtin_tasks(**kwargs)


def test_fresh_cases_reject_wrong_boundaries_dedupe_and_extra_operations():
    for task in builtin_tasks(seed=617, variants=2):
        if task["horizon"] != "long":
            continue
        stages = task["stages"]
        filter_recipe = copy.deepcopy(stages[3]["_fixture"]["reference_recipe"])
        filter_recipe[1]["cmp"] = "gt"
        key = stages[1]["_fixture"]["reference_recipe"][0]["key"]
        for index, wrong in (
            (0, [{"op": "filter", "key": "debug", "cmp": "eq", "value": "discard"}]
             + stages[0]["_fixture"]["reference_recipe"]),
            (0, [{"op": "cast", "key": key, "type": "int"}]
             + stages[0]["_fixture"]["reference_recipe"]),
            (3, filter_recipe),
            (3, stages[3]["_fixture"]["reference_recipe"][1:]),
            (4, [{"op": "dedupe", "keys": ["team"]}]),
            (7, [{"op": "sort", "keys": ["total"], "descending": False}]),
            (7, [{"op": "sort", "keys": ["total"], "descending": True}]),
            (4, [{"op": "sort", "keys": ["quantity"], "descending": True},
                 {"op": "dedupe", "keys": ["id"]}]),
            (7, [{"op": "sort", "keys": ["team"], "descending":
                  not stages[7]["_fixture"]["reference_recipe"][0]["descending"]}]),
        ):
            stage = stages[index]
            assert not verify_recipe(stage, json.dumps(wrong), stage["_fixture"]["previous"])["accepted"]


@pytest.mark.parametrize("seed", [0, 617, 618])
def test_private_cases_reject_omitted_sort_and_incomplete_predicates(seed):
    directions = set()
    for task in builtin_tasks(seed=seed, variants=2):
        stages = task["stages"]
        final_stage = stages[-1]
        recipe = final_stage["_fixture"]["reference_recipe"]
        directions.add(recipe[-1]["descending"])
        # On long tasks this is []; on medium tasks this retains aggregation.
        without_sort = recipe[:-1]
        assert not verify_recipe(final_stage, json.dumps(without_sort),
                                 final_stage["_fixture"]["previous"])["accepted"]

        cast_stage = stages[2 if task["horizon"] == "long" else 0]
        cast_and_drop = cast_stage["_fixture"]["reference_recipe"] + [
            {"op": "filter", "key": "quantity", "cmp": "gt", "value": 0}]
        assert not verify_recipe(cast_stage, json.dumps(cast_and_drop),
                                 cast_stage["_fixture"]["previous"])["accepted"]

        filter_stage = stages[3 if task["horizon"] == "long" else 1]
        incomplete = copy.deepcopy(filter_stage["_fixture"]["reference_recipe"])
        incomplete[1]["cmp"] = "ne"
        incomplete[1]["value"] -= 1
        assert not verify_recipe(filter_stage, json.dumps(incomplete),
                                 filter_stage["_fixture"]["previous"])["accepted"]
    assert directions == {False, True}
