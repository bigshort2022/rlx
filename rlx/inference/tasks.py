"""Synthetic data-maintenance workflows with private independent semantic cases.

These are benchmark fixtures, not production tasks or evidence of economic value.
Only stage['prompt'] is public; never send the stage dictionary to a model.
"""

from __future__ import annotations

from copy import deepcopy
import json
import random

from .prompts import PROMPT_TEMPLATE

HORIZON_STAGE_COUNTS = {"medium": (3,), "long": (8, 10, 11, 12)}


def _records(prefix, numeric_key, threshold, rng, *, adversarial=False):
    # Every case includes a boundary, below-boundary, inactive and conflicting
    # duplicate. Two distinct IDs share a team, so dedupe-by-team is not valid.
    high = 3 * threshold + rng.randint(30, 50)
    higher = high + rng.randint(30, 60)
    first, duplicate = (higher, high) if adversarial else (high, higher)
    # Ordinary alpha totals are below zeta; adversarial alpha totals exceed it.
    # Sorting by total therefore cannot masquerade as lexical sorting by team.
    alpha = 2 * first if adversarial else threshold + rng.randint(1, 8)
    tail = 3 * first if adversarial else threshold + rng.randint(9, 15)
    values = (first, alpha, duplicate, threshold - 1, higher, threshold, tail)
    ids = ("a", "b", "a", "c", "d", "e", "f")
    teams = ("zeta", "alpha", "zeta", "alpha", "zeta", "alpha", "alpha")
    labels = ("discard", "discard", "duplicate", "negative", "inactive", "boundary", "sum")
    rows = [
        {"id": prefix + "_" + identity, "team": prefix + "_" + team,
         numeric_key: str(value), "state": "paused" if identity == "d" else "ready", "debug": label}
        for identity, team, value, label in zip(ids, teams, values, labels)
    ]
    if adversarial:
        # Row-preserving stages must retain nonpositive values; lower bounds
        # must reject more than just the single boundary-neighbor example.
        for identity, value in zip(("g", "h", "i"), (-rng.randint(1, 30), 0, threshold - 2)):
            rows.append({"id": prefix + "_" + identity, "team": prefix + "_alpha",
                         numeric_key: str(value), "state": "ready", "debug": "discard"})
    return rows


def _oracle(rows, step, numeric_key, threshold=0, descending=False):
    """Domain oracle deliberately independent of recipe parsing/execution."""
    if step == "project":
        return [{"id": r["id"], "team": r["team"], numeric_key: r[numeric_key], "state": r["state"]} for r in rows]
    if step == "rename":
        return [{"id": r["id"], "team": r["team"], "quantity": r[numeric_key], "state": r["state"]} for r in rows]
    if step == "cast":
        return [{"id": r["id"], "team": r["team"], "quantity": int(r["quantity"]), "state": r["state"]} for r in rows]
    if step == "filter":
        return [dict(r) for r in rows if r["state"] == "ready" and r["quantity"] >= threshold]
    if step == "dedupe":
        first = {}
        for row in rows:
            if row["id"] not in first:
                first[row["id"]] = dict(row)
        return list(first.values())
    if step == "measure":
        return [{"team": r["team"], "quantity": r["quantity"]} for r in rows]
    if step == "aggregate":
        totals = {}
        for row in rows:
            team = row["team"]
            totals[team] = totals.get(team, 0) + row["quantity"]
        return [{"team": team, "total": total} for team, total in totals.items()]
    if step == "sort":
        return sorted(rows, key=lambda r: r["team"], reverse=descending)
    raise ValueError("Unknown fixture oracle step")


def _schema(rows):
    return {key: type(value).__name__ for key, value in rows[0].items()}


def _task(split, horizon, domain, seed, variant):
    # Paired train/test tasks use disjoint numeric fields and thresholds, and
    # opposite sort directions: different IDs alone would not be a held-out task.
    rng = random.Random(f"rlx-maintenance-v2:{seed}:{horizon}:{domain}:{variant}")
    nonce = f"{rng.getrandbits(48):012x}"
    numeric_key = f"{domain}_{split}_{nonce}_text"
    task_id = f"{split}-{domain}-{horizon}-v2-s{seed}-n{variant}"
    threshold = 2 * rng.randint(1, 40) + (split == "test")
    descending = bool(rng.getrandbits(1)) != (split == "test")
    prefix = f"{split}_{nonce}"
    public = _records("example_" + prefix, numeric_key, threshold, rng)
    hidden = [_records(f"private_{prefix}_{case}", numeric_key, threshold, rng)
              for case in range(2)]
    # First-seen group order varies independently of the requested sort order.
    # Omitting the final sort must fail for ascending AND descending tasks.
    hidden[1][0], hidden[1][1] = hidden[1][1], hidden[1][0]
    hidden.append(_records(f"private_{prefix}_adversarial", numeric_key, threshold, rng,
                           adversarial=True))
    # A no-ready case checks empty propagation; retain independent nonempty cases.
    empty_case = _records(f"private_{prefix}_empty", numeric_key, threshold, rng)
    for row in empty_case:
        row["state"] = "paused"
    hidden.append(empty_case)
    steps = ["project", "rename", "cast", "filter", "dedupe", "measure", "aggregate", "sort"]
    requirements = {
        step: text.format(numeric_key=numeric_key, threshold=threshold,
                          direction="descending" if descending else "ascending")
        for step, text in PROMPT_TEMPLATE["requirements"].items()
    }
    reference = {
        "project": [{"op": "project", "keys": ["id", "team", numeric_key, "state"]}],
        "rename": [{"op": "rename", "key": numeric_key, "output_key": "quantity"}],
        "cast": [{"op": "cast", "key": "quantity", "type": "int"}],
        "filter": [{"op": "filter", "key": "state", "cmp": "eq", "value": "ready"},
                   {"op": "filter", "key": "quantity", "cmp": "ge", "value": threshold}],
        "dedupe": [{"op": "dedupe", "keys": ["id"]}],
        "measure": [{"op": "project", "keys": ["team", "quantity"]}],
        "aggregate": [{"op": "aggregate", "group_by": ["team"], "key": "quantity", "reducer": "sum", "output_key": "total"}],
        "sort": [{"op": "sort", "keys": ["team"], "descending": descending}],
    }
    groups = [[step] for step in steps] if horizon == "long" else [steps[:3], steps[3:6], steps[6:]]
    stages, previous = [], None
    for index, group in enumerate(groups):
        stage_id = f"{task_id}/stage-{index + 1}"
        public_input, hidden_inputs = deepcopy(public), deepcopy(hidden)
        input_schema = _schema(public_input)
        for step in group:
            public = _oracle(public, step, numeric_key, threshold, descending)
            hidden = [_oracle(rows, step, numeric_key, threshold, descending) for rows in hidden]
        contract = {"requirements": {step: requirements[step] for step in group},
                    "input_schema": input_schema}
        if previous is None:
            source = PROMPT_TEMPLATE["first_input"].format(
                records=json.dumps(public_input, sort_keys=True, separators=(",", ":")))
        else:
            source = PROMPT_TEMPLATE["dependent_input"]
        prompt = PROMPT_TEMPLATE["stage"].format(
            domain=domain, task_id=task_id, stage_number=index + 1, stage_count=len(groups),
            contract=json.dumps(contract, separators=(",", ":")), source=source,
            grammar=PROMPT_TEMPLATE["grammar"])
        stages.append({"id": stage_id, "prompt": prompt, "_fixture": {
            "input": public_input, "expected": deepcopy(public), "previous": deepcopy(previous),
            "cases": [{"input": old, "expected": deepcopy(new)} for old, new in zip(hidden_inputs, hidden)],
            "reference_recipe": [deepcopy(op) for step in group for op in reference[step]],
        }})
        previous = {"schema": "rlx-recipe-artifact/1", "stage_id": stage_id, "records": deepcopy(public)}
    return {"id": task_id, "split": split, "horizon": horizon, "stages": stages}


def builtin_tasks(*, seed: int = 0, variants: int = 1) -> list[dict]:
    """Return deterministic v2 fixtures, independent of prior calls/global RNG.

    Seed is an unsigned 64-bit integer; variants is 1..4 (8..32 tasks).
    Order is split (train, test), horizon (medium, long), domain (billing,
    support), then variant (0..variants-1). Thus variants=2 yields 16 tasks.
    Public and private data, input numeric fields, thresholds and sort direction
    vary by seed. Fixed-size cases and the variant bound keep the complete
    dataset within the companion's 4 MiB source budget (256 KiB per task).
    """
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(variants) is not int or not 1 <= variants <= 4:
        raise ValueError("variants must be an integer from 1 to 4")
    return [_task(split, horizon, domain, seed, variant)
            for split in ("train", "test") for horizon in ("medium", "long")
            for domain in ("billing", "support") for variant in range(variants)]
