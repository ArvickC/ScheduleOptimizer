from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def write_manager_summary(
    M,
    res,
    outdir,
    *,
    block_hours,
    schedule_metrics,
    run_metrics,
    final_is_stage2,
    tol=1e-6,
):
    if getattr(res, "x", None) is None:
        print("Skipping manager summary: no solution available.")
        return

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    def finite_number(value):
        if value is None:
            return None
        value = float(value)
        return value if np.isfinite(value) else None

    # Coverage slacks come in two parts per block: "s?" = the part after the rest window and
    # "s?r" = the rest window (first rest_minutes). M.slack_hours gives how long each part lasts,
    # so amount * duration = person-hours (or skill-point-hours) short. A model without the
    # rest-window split (shift-only stage 1) has only the "s?" variables, each a full block.
    groups = {
        "headcount": ("sN", "sNr"),
        "skill": ("sS", "sSr"),
        "experienced": ("sE", "sEr"),
        "trainee": ("sT", "sTr"),       # trainees on the floor without the required mentor
    }
    group_of = {name: g for g, names in groups.items() for name in names}
    durations = getattr(M, "slack_hours", {}) or {}
    coverage = {g: {"blocks": set(), "hours": 0.0, "worst": 0.0} for g in groups}

    values = {"v": [], "dev": []}
    problem_blocks = set()

    for key, i in M.idx.items():
        name = key[0]

        if name not in values and name not in group_of:
            continue

        amount = max(0.0, float(res.x[i]))

        if amount <= tol:
            continue

        if name in values:
            values[name].append(amount)
            continue

        block = (key[1], key[2])
        g = coverage[group_of[name]]
        g["blocks"].add(block)
        g["hours"] += amount * durations.get(name, block_hours)
        g["worst"] = max(g["worst"], amount)
        problem_blocks.add(block)

    gap = finite_number(getattr(res, "mip_gap", None))
    # The solver's proven lower bound for the model it solved. Single-stage: a bound on the true
    # optimum of the whole problem. Stage 2: only a bound for break placement with shifts fixed.
    dual_bound = finite_number(getattr(res, "mip_dual_bound", None))
    objective = finite_number(getattr(res, "fun", None))
    is_single_stage = run_metrics.get("run_mode") == "single_stage"
    coverage_entries = sum(len(g["blocks"]) for g in coverage.values())

    row = {
        **schedule_metrics,
        **run_metrics,

        "generated_at_utc": datetime.now(timezone.utc).isoformat(),

        # *_entries = number of half-hour blocks with that kind of shortage (any part of the block)
        "headcount_shortage_entries": len(coverage["headcount"]["blocks"]),
        "headcount_shortage_person_hours": coverage["headcount"]["hours"],
        "worst_headcount_shortage": coverage["headcount"]["worst"],

        "skill_shortage_entries": len(coverage["skill"]["blocks"]),
        "skill_shortage_point_hours": coverage["skill"]["hours"],

        "experienced_shortage_entries": len(coverage["experienced"]["blocks"]),
        "experienced_shortage_person_hours": coverage["experienced"]["hours"],

        "trainee_without_mentor_entries": len(coverage["trainee"]["blocks"]),
        "trainee_without_mentor_person_hours": coverage["trainee"]["hours"],

        "coverage_slack_entries": coverage_entries,
        "coverage_problem_blocks": len(problem_blocks),
        "positive_shortage_entries": coverage_entries + len(values["v"]),
        "positive_target_deviation_entries": len(values["dev"]),

        "minimum_hours_shortfall_total": sum(values["v"]),
        "employees_below_minimum": len(values["v"]),
        "largest_employee_shortfall_hours":
            max(values["v"], default=0.0),
        "target_hours_deviation_total": sum(values["dev"]),

        "final_objective":
            finite_number(getattr(res, "fun", None)),
        "overall_gap_percent": (
            100.0 * gap
            if is_single_stage and gap is not None
            else None
        ),
        "overall_dual_bound": (
            dual_bound if is_single_stage else None
        ),
        "overall_abs_gap": (
            objective - dual_bound
            if is_single_stage and objective is not None and dual_bound is not None
            else None
        ),
        "stage2_dual_bound": (
            dual_bound if final_is_stage2 else None
        ),

        "stage2_gap_percent":
            100.0 * gap
            if final_is_stage2 and gap is not None
            else None,
        "stage2_status":
            getattr(res, "status", None)
            if final_is_stage2 else None,
        "stage2_message":
            str(getattr(res, "message", ""))
            if final_is_stage2 else None,

        "optimality_scope": (
            "Full single-stage model"
            if is_single_stage
            else (
                "Break placement only; shifts fixed"
                if final_is_stage2
                else "Neighborhood heuristic; no global certificate"
            )
        ),
    }

    summary = pd.DataFrame([row])
    summary.to_csv(outdir / "manager_summary.csv", index=False)

    print("Wrote manager_summary.csv")