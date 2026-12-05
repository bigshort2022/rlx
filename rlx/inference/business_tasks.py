"""Bounded synthetic business workflows, with independent private Python oracles.

Only stage['prompt'] is public. Settlement tables contain preaggregated signed
integer-cent totals, not a transaction ledger. No production recipe answers are
exported, and these synthetic reports are not evidence of financial returns.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from .prompts import PROMPT_TEMPLATE


def _collections_source(prefix, policy, shift, *, complete):
    cutoff = policy["cutoff_day"]
    amount = 100 + shift
    # Same invoice ID in two currencies, conflicting duplicate, due boundaries,
    # exact settlement, overpayment, zero/negative invoice, refund, missing match.
    specifications = [
        ("a", "zeta", "USD", amount, cutoff - 1, "issued", amount - 60),
        # Private zeta USD and EUR totals both equal 90, USD encountered first.
        ("a", "zeta", "EUR", amount - 10, cutoff - 1, "issued", amount - (100 if complete else 80)),
        ("b", "alpha", "USD", amount, cutoff, "issued", 0),
        ("c", "beta", "USD", amount, cutoff + 1, "issued", 0),
        ("a", "omega" if complete else "zeta", "USD", amount + 999, cutoff - 1, "issued", amount - 60),
        ("d", "alpha", "USD", amount, cutoff - 1, "issued", amount),
        ("e", "beta", "USD", amount, cutoff - 1, "issued", amount + 20),
        ("f", "alpha", "USD", 0, cutoff - 1, "issued", 0),
        ("g", "beta", "USD", -10, cutoff - 1, "issued", 0),
        ("h", "alpha", "USD", amount, cutoff - 1, "issued", -25),
        ("i", "zeta", "USD", 30, cutoff - 1, "issued", None),
        ("j", "beta", "EUR", amount, cutoff - 1, "draft", 0),
        ("k", "alpha", "USD", 41, cutoff - 1, "issued", 40),
        ("l", "beta", "EUR", 39, cutoff - 1, "issued", 40),
        ("n", "beta", "EUR", 70, cutoff - 1, "issued", 0),
    ]
    rows, payments, seen = [], [], set()
    for identity, customer, currency, invoice, due, status, paid in specifications:
        if not complete and identity in {"c", "e", "f", "g", "l", "n"}:
            continue
        invoice_id = f"{prefix}_{identity}"
        rows.append({"invoice_id": invoice_id, "customer": f"{prefix}_{customer}",
                     "currency": currency, "invoice_cents": str(invoice),
                     "due_day": str(due), "status": status, "debug": "discard"})
        key = (invoice_id, currency)
        if paid is not None and key not in seen:
            payments.append({"invoice_id": invoice_id, "currency": currency, "paid_cents": paid})
            seen.add(key)
    return rows, {"payments": payments}


def _sla_source(prefix, policy, shift, *, complete):
    limit = policy["tier_limit_seconds"] + shift
    default = policy["default_limit_seconds"]
    # Delay zero, negative, below/exact/above limits, zero-limit tier, missing
    # tier, cancellations and conflicting revisions are all ordinary inputs.
    specifications = [
        ("a", "zeta", "gold", limit + 1, "completed", 1),
        ("b", "alpha", "standard", limit + 20, "completed", 1),
        ("c", "beta", "gold", 0, "completed", 1),
        ("d", "alpha", "gold", -1, "completed", 1),
        ("e", "beta", "gold", limit + 98, "completed", 0),
        ("e", "beta", "gold", limit + 99, "cancelled", 1),
        ("f", "alpha", "unknown", default + 5, "completed", 1),
        ("a", "omega" if complete else "zeta", "gold", limit - 1, "completed", 2),
        ("g", "alpha", "gold", limit - 1, "completed", 1),
        ("h", "beta", "standard", limit + 22, "completed", 1),
        ("i", "zeta", "gold", limit + 3, "completed", 1),
        ("j", "beta", "standard", limit + 22, "completed", 1),
        ("k", "beta", "immediate", 0, "completed", 1),
        ("l", "alpha", "immediate", 1, "completed", 1),
        ("m", "beta", "immediate", -2, "completed", 1),
    ]
    rows = []
    for identity, team, tier, delay, status, revision in specifications:
        if not complete and identity in {"c", "g", "k", "l", "m"}:
            continue
        opened = 1000 + shift
        rows.append({"event_id": f"{prefix}_{identity}", "team": f"{prefix}_{team}",
                     "tier": f"{prefix}_{tier}", "opened_s": str(opened),
                     "responded_s": str(opened + delay), "status": status,
                     "revision": str(revision), "debug": "discard"})
    return rows, {"tiers": [
        {"tier": f"{prefix}_gold", "limit_seconds": limit},
        {"tier": f"{prefix}_standard", "limit_seconds": limit + 20},
        {"tier": f"{prefix}_immediate", "limit_seconds": 0},
    ]}


def _collections_oracle(rows, step, tables, policy):
    """Business calculation only: no recipe parser, executor or model calls."""
    if step == "invoice_fields":
        return [{key: row[key] for key in ("invoice_id", "customer", "currency", "invoice_cents", "due_day", "status")}
                for row in rows]
    if step == "integer_amounts_dates":
        return [dict(row, invoice_cents=int(row["invoice_cents"]), due_day=int(row["due_day"])) for row in rows]
    if step == "issued_invoices":
        return [dict(row) for row in rows if row["status"] == "issued"]
    if step == "invoice_identity":
        unique = {}
        for row in rows:
            unique.setdefault((row["invoice_id"], row["currency"]), dict(row))
        return list(unique.values())
    if step == "settled_amounts":
        paid = {(row["invoice_id"], row["currency"]): row["paid_cents"] for row in tables["payments"]}
        return [dict(row, paid_cents=paid.get((row["invoice_id"], row["currency"]), 0)) for row in rows]
    if step == "invoice_balances":
        return [dict(row, outstanding_cents=row["invoice_cents"] - row["paid_cents"]) for row in rows]
    if step == "overdue_invoices":
        if policy["due_inclusive"]:
            return [dict(row) for row in rows if row["due_day"] <= policy["cutoff_day"]]
        return [dict(row) for row in rows if row["due_day"] < policy["cutoff_day"]]
    if step == "positive_exposure":
        return [dict(row) for row in rows if row["outstanding_cents"] > 0]
    if step == "exposure_fields":
        return [{"customer": row["customer"], "currency": row["currency"], "outstanding_cents": row["outstanding_cents"]}
                for row in rows]
    if step == "customer_currency_totals":
        totals = {}
        for row in rows:
            key = (row["customer"], row["currency"])
            totals[key] = totals.get(key, 0) + row["outstanding_cents"]
        return [{"customer": customer, "currency": currency, "exposure_cents": total}
                for (customer, currency), total in totals.items()]
    if step == "exposure_order":
        # Two independent ordering passes specify mixed-direction stable ties.
        ordered = sorted(rows, key=lambda row: (row["customer"], row["currency"]))
        return sorted(ordered, key=lambda row: row["exposure_cents"], reverse=policy["descending"])
    raise ValueError("Unknown collections oracle step")


def _sla_oracle(rows, step, tables, policy):
    """Response-event semantics independent of the recipe implementation."""
    if step == "response_fields":
        return [{key: row[key] for key in ("event_id", "team", "tier", "opened_s", "responded_s", "status", "revision")}
                for row in rows]
    if step == "integer_timestamps":
        return [dict(row, opened_s=int(row["opened_s"]), responded_s=int(row["responded_s"]), revision=int(row["revision"]))
                for row in rows]
    if step == "event_identity":
        ordered = sorted(rows, key=lambda row: row["revision"], reverse=True) if policy["latest_revision"] else rows
        unique = {}
        for row in ordered:
            unique.setdefault(row["event_id"], dict(row))
        return list(unique.values())
    if step == "eligible_responses":
        return [dict(row) for row in rows if row["status"] == "completed"]
    if step == "tier_limits":
        limits = {row["tier"]: row["limit_seconds"] for row in tables["tiers"]}
        return [dict(row, limit_seconds=limits.get(row["tier"], policy["default_limit_seconds"])) for row in rows]
    if step == "response_delays":
        return [dict(row, delay_seconds=row["responded_s"] - row["opened_s"]) for row in rows]
    if step == "nonnegative_delays":
        return [dict(row) for row in rows if row["delay_seconds"] >= 0]
    if step == "excess_delays":
        return [dict(row, excess_seconds=row["delay_seconds"] - row["limit_seconds"]) for row in rows]
    if step == "strict_breaches":
        return [dict(row) for row in rows if row["excess_seconds"] > 0]
    if step == "exception_fields":
        return [{"team": row["team"], "tier": row["tier"], "excess_seconds": row["excess_seconds"]} for row in rows]
    if step == "exception_counts":
        counts = {}
        for row in rows:
            key = (row["team"], row["tier"])
            counts[key] = counts.get(key, 0) + 1
        return [{"team": team, "tier": tier, "breach_count": count} for (team, tier), count in counts.items()]
    if step == "exception_order":
        ordered = sorted(rows, key=lambda row: (row["team"], row["tier"]))
        return sorted(ordered, key=lambda row: row["breach_count"], reverse=policy["descending"])
    raise ValueError("Unknown SLA oracle step")


def _collections_steps(policy):
    boundary = "less than or equal to" if policy["due_inclusive"] else "strictly less than"
    direction = "descending" if policy["descending"] else "ascending"
    return [
        ("invoice_fields", "Keep exactly invoice_id, customer, currency, invoice_cents, due_day, status; remove debug and all other fields. Do not remove any rows."),
        ("integer_amounts_dates", "Cast invoice_cents and due_day from decimal text to exact integers. Do not filter zero or negative values."),
        ("issued_invoices", "Keep only rows with status exactly equal to issued."),
        ("invoice_identity", "Deduplicate using the composite identity invoice_id AND currency, keeping the FIRST row in the current order. Different currencies never collide; conflicting duplicates are not summed."),
        ("settled_amounts", "Left-lookup the payments table on exactly invoice_id AND currency. Copy paid_cents to new paid_cents; missing identity defaults to integer 0. Reference identities are unique. These are preaggregated signed settlement totals, NOT individual payments or a full ledger reconstruction; negative paid_cents represents net refunds. Do not aggregate, clamp or drop rows."),
        ("invoice_balances", "Append integer outstanding_cents = invoice_cents minus paid_cents. Retain zero/negative results; do not clamp balances or refunds."),
        ("overdue_invoices", f"Keep only rows with integer due_day {boundary} {policy['cutoff_day']}. This is the complete overdue policy; no clock or date parsing is required."),
        ("positive_exposure", "Keep only rows with outstanding_cents strictly greater than integer 0. Exact-zero settlements and overpayments are excluded; do not filter by original invoice_cents."),
        ("exposure_fields", "Keep exactly customer, currency, outstanding_cents. Retain every row, including repeated customer/currency pairs."),
        ("customer_currency_totals", "Group by customer AND currency; sum outstanding_cents into integer exposure_cents. Emit only customer, currency, exposure_cents in first-seen group order. Never sum across currencies."),
        ("exposure_order", f"Sort exposure_cents numerically {direction}; ties must be customer ascending then currency ascending lexically. With stable sorts, sort customer/currency ascending first, then exposure_cents {direction}. Retain all rows and fields."),
    ]


def _sla_steps(policy):
    dedupe = (
        "First stably sort ALL rows by integer revision descending; then deduplicate by event_id only, keeping the FIRST row in that sorted order. Equal revisions retain their original order. Retain the sorted first-occurrence order."
        if policy["latest_revision"] else
        "Deduplicate by event_id only, keeping the FIRST row in current input order, regardless of revision. Preserve first-occurrence order."
    )
    direction = "descending" if policy["descending"] else "ascending"
    return [
        ("response_fields", "Keep exactly event_id, team, tier, opened_s, responded_s, status, revision; remove debug and all other fields. Do not remove any rows."),
        ("integer_timestamps", "Cast opened_s, responded_s and revision from decimal text to exact integers. Timestamps are seconds on the same origin; no timezone or clock conversion is needed."),
        ("event_identity", dedupe + " Do not filter statuses yet; a winning cancelled event must suppress its older completed duplicate."),
        ("eligible_responses", "Keep only rows with status exactly completed. Cancelled and all other statuses are excluded; no response-time condition applies yet."),
        ("tier_limits", f"Left-lookup tiers on tier only, copying limit_seconds into new limit_seconds. A missing tier uses integer {policy['default_limit_seconds']}. Reference identities are unique; limits are nonnegative integer seconds, including zero. Preserve every input row."),
        ("response_delays", "Append integer delay_seconds = responded_s minus opened_s. Preserve negative and zero delays at this stage."),
        ("nonnegative_delays", "Keep only rows with delay_seconds greater than or equal to integer 0. Negative delays are invalid response events and excluded, never clamped; zero-delay responses remain."),
        ("excess_delays", "Append integer excess_seconds = delay_seconds minus limit_seconds. Retain negative, zero and positive excess values."),
        ("strict_breaches", "Keep only rows with excess_seconds strictly greater than integer 0. Responding exactly at the tier limit is NOT a breach; the rule also applies to zero limits and missing-tier defaults."),
        ("exception_fields", "Keep exactly team, tier, excess_seconds for each breach event; retain repeated team/tier pairs."),
        ("exception_counts", "Group by team AND tier; count rows into integer breach_count (not the sum of excess_seconds). Emit only team, tier, breach_count in first-seen group order; empty input emits no groups."),
        ("exception_order", f"Sort breach_count numerically {direction}; ties must be team ascending then tier ascending lexically. With stable sorts, sort team/tier ascending first, then breach_count {direction}. Retain all rows and fields."),
    ]


def _task(split, domain, seed, variant):
    heldout = split == "test"
    nonce = hashlib.sha256(f"business-v1:{seed}:{domain}:{variant}".encode()).hexdigest()[:10]
    prefix = f"{split}_{nonce}"
    task_id = f"{split}-{domain}-long-v1-s{seed}-n{variant}"
    policy = {"descending": bool((seed + variant) % 2) != heldout}
    if domain == "collections":
        policy.update(cutoff_day=100 + 2 * (seed % 97) + 8 * variant + heldout,
                      due_inclusive=heldout != bool(variant % 2))
        source, oracle, steps = _collections_source, _collections_oracle, _collections_steps(policy)
        lookup_step, excluded = "settled_amounts", "draft"
    else:
        limit = 30 + 2 * (seed % 31) + 8 * variant + heldout
        policy.update(tier_limit_seconds=limit, default_limit_seconds=limit + 15,
                      latest_revision=heldout != bool(variant % 2))
        source, oracle, steps = _sla_source, _sla_oracle, _sla_steps(policy)
        lookup_step, excluded = "tier_limits", "cancelled"
    public, public_tables = source(f"example_{prefix}", policy, seed % 13 + variant * 5, complete=False)
    edge, edge_tables = source(f"private_{prefix}", policy, seed % 17 + variant * 7 + 9, complete=True)
    excluded_rows = [
        dict(edge[0], status=excluded),
        dict(edge[1], status="pending" if domain == "collections" else "open"),
    ]
    hidden = [edge, list(reversed(edge)), [], excluded_rows]
    hidden_tables = [edge_tables, edge_tables, edge_tables, edge_tables]
    stages, previous = [], None
    for index, (step, requirement) in enumerate(steps):
        public_input, hidden_inputs = public, hidden
        public = oracle(public_input, step, public_tables, policy)
        hidden = [oracle(rows, step, tables, policy) for rows, tables in zip(hidden_inputs, hidden_tables, strict=True)]
        tables = public_tables if step == lookup_step else {}
        contract = {
            "requirements": {step: requirement + " Unless changed above, preserve all rows, fields, values, types and row order. Empty input yields []."},
            "input_schema": {key: type(value).__name__ for key, value in public_input[0].items()},
            "parameters": {key: value for key, value in policy.items() if key != "tier_limit_seconds"},
        }
        if tables:
            contract["reference_tables"] = tables
            contract["reference_schema"] = {
                name: {key: type(value).__name__ for key, value in rows[0].items()} for name, rows in tables.items()
            }
            contract["reference_context"] = "These are the public named reference tables. Apply the lookup to each dataset's own table, not hardcoded values from these examples."
        source_text = (PROMPT_TEMPLATE["first_input"].format(records=json.dumps(public_input, separators=(",", ":")))
                       if previous is None else PROMPT_TEMPLATE["dependent_input"])
        stage_id = f"{task_id}/stage-{index + 1}"
        stages.append({
            "id": stage_id,
            "prompt": PROMPT_TEMPLATE["stage"].format(
                domain=domain, task_id=task_id, stage_number=index + 1, stage_count=len(steps),
                contract=json.dumps(contract, separators=(",", ":")), source=source_text,
                grammar=PROMPT_TEMPLATE["grammar"]),
            "_fixture": {
                "input": deepcopy(public_input), "expected": deepcopy(public),
                "previous": deepcopy(previous), "tables": deepcopy(tables),
                "cases": [
                    {"input": deepcopy(old), "expected": deepcopy(new),
                     "tables": deepcopy(reference if step == lookup_step else {})}
                    for old, new, reference in zip(hidden_inputs, hidden, hidden_tables, strict=True)
                ],
            },
        })
        previous = {"schema": "rlx-recipe-artifact/1", "stage_id": stage_id, "records": public}
    return {"id": task_id, "split": split, "horizon": "long", "stages": stages}


def business_tasks(*, seed: int = 0, variants: int = 1) -> list[dict]:
    """Return train/test × collections/SLA × variants, in that order.

    Seed is an unsigned 64-bit integer; variants is 1..4. Defaults yield four
    tasks (two held out); variants=2 yields eight (four held out). Collections
    has 11 dependent stages; SLA has 12. Split/variant policies vary cutoffs,
    boundary inclusion, duplicate selection and report direction, not only IDs.
    Generation uses no global RNG and never modifies a previously returned task.
    Every fixture/case owns its tables; only lookup stages need nonempty tables.
    """
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(variants) is not int or not 1 <= variants <= 4:
        raise ValueError("variants must be an integer from 1 to 4")
    return [_task(split, domain, seed, variant)
            for split in ("train", "test") for domain in ("collections", "sla") for variant in range(variants)]
