"""Optimize breaks for one day's supplied shifts."""

import argparse
import contextlib
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult

from config import Config
from parse_barista_data import BLOCK, DAYS, _fmt, load_inputs
from solve import build_model, check_solution, extract, fix_shifts, repair_breaks, schedule_metrics


def _time_minutes(value):
    if not isinstance(value, str):
        raise ValueError("shift times must be strings such as '7:00am'")
    match = re.fullmatch(r"\s*(1[0-2]|[1-9]):(00|30)\s*([ap]m)\s*", value, re.I)
    if not match:
        raise ValueError(f"invalid shift time {value!r}; use a half-hour time such as '7:00am'")
    hour, minute, period = match.groups()
    return (int(hour) % 12 + (12 if period.lower() == "pm" else 0)) * 60 + int(minute)


def optimize_breaks(json_file, *, use_stage3=False, cfg=None):
    """Return a JSON-serializable break plan for the shifts in json_file.

    Stage 3 may change or remove shifts. The input describes only one day, so weekly
    requested-hour targets, the weekly labor budget, and cross-day rest cannot be assessed.
    """
    cfg = (cfg if cfg is not None else Config()).validate()
    if use_stage3 and cfg.stage3_time <= 0:
        raise ValueError("Stage 3 requires stage3_time > 0")
    cfg = replace(cfg, max_total_paid_hours=None, w_hours_dev=0.0)

    with Path(json_file).open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("input must be a JSON object")
    day_name = data.get("day")
    if not isinstance(day_name, str) or day_name.lower() not in [d.lower() for d in DAYS]:
        raise ValueError("day must be a full weekday name, e.g. 'Monday'")
    day = [d.lower() for d in DAYS].index(day_name.lower())
    shifts = data.get("shifts")
    if not isinstance(shifts, list) or not shifts:
        raise ValueError("shifts must be a non-empty array")

    staff, avail, demand = load_inputs(cfg.staff_file, cfg.min_barista_file, cfg.min_skill_file, cfg)
    ids = {str(b): b for b in staff.barista_id}
    if len(ids) != len(staff):
        raise ValueError("staff file contains duplicate barista IDs")
    grid = demand[demand.day == day].sort_values("h")
    first, end = int(grid.start_min.iloc[0]), int(grid.start_min.iloc[-1]) + BLOCK
    n = len(grid)
    selected, sol = [], {}
    for shift in shifts:
        if not isinstance(shift, dict):
            raise ValueError("each shift must be an object")
        bid = shift.get("barista_id")
        if not isinstance(bid, str) or bid not in ids:
            raise ValueError(f"unknown barista_id: {bid!r}")
        b = ids[bid]
        if b in selected:
            raise ValueError(f"duplicate shift for barista {bid!r}")
        start, stop = _time_minutes(shift.get("start")), _time_minutes(shift.get("end"))
        if start < first:
            start += 1440
        if stop <= start:
            stop += 1440
        if start < first or stop > end or start >= stop:
            raise ValueError(f"{bid}: shift is outside {DAYS[day]}'s modeled hours")
        x = np.zeros(n, dtype=int)
        x[(start - first) // BLOCK:(stop - first) // BLOCK] = 1
        sol[b, day] = {"x": x, "r": np.zeros(n, dtype=int), "m": np.zeros(n, dtype=int)}
        selected.append(b)

    staff = staff[staff.barista_id.isin(selected)].copy()
    # A weekly target is not a meaningful target for a single day.
    staff["req_min"] = 0.0
    staff["req_target"] = 0.0
    avail = avail[(avail.day == day) & avail.barista_id.isin(selected)].copy()
    demand = grid.copy()
    bad = check_solution(sol, staff, avail, cfg, shifts_only=True)
    if bad:
        raise ValueError("invalid shifts: " + "; ".join(bad))

    model = build_model(staff, avail, demand, cfg, use_u=True)
    fix_shifts(model, sol)
    result = model.solve(cfg.time_limit2, cfg.gap, disp=not cfg.quiet)
    if result.x is None:
        raise RuntimeError(f"Stage 2 found no break plan: {result.message}")
    gap = getattr(result, "mip_gap", None)
    stage2 = {
        "message": str(result.message),
        "objective": float(result.fun),
        "relative_gap": float(gap) if gap is not None and math.isfinite(gap) else None,
    }

    if use_stage3:
        model, x, _ = repair_breaks(staff, avail, demand, cfg, result.x)
        result = OptimizeResult(x=x)
    sol = extract(model, result, staff, avail)
    bad = check_solution(sol, staff, avail, cfg)
    if bad:
        raise RuntimeError("solver returned an invalid plan: " + "; ".join(bad))

    output = []
    for b in selected:
        s = sol[b, day]
        worked = np.flatnonzero(s["x"])
        if not len(worked):
            output.append({"barista_id": str(b), "start": None, "end": None,
                           "rest_breaks": [], "meal_break": None, "paid_hours": 0.0})
            continue
        rests = [
            {"start": _fmt(first + int(i) * BLOCK),
             "end": _fmt(first + int(i) * BLOCK + cfg.rest_minutes)}
            for i in np.flatnonzero(s["r"])
        ]
        meals = np.flatnonzero(s["m"])
        meal = None
        if len(meals):
            minute = first + int(meals[0]) * BLOCK
            meal = {"start": _fmt(minute), "end": _fmt(minute + BLOCK)}
        output.append({
            "barista_id": str(b),
            "start": _fmt(first + int(worked[0]) * BLOCK),
            "end": _fmt(first + (int(worked[-1]) + 1) * BLOCK),
            "rest_breaks": rests,
            "meal_break": meal,
            "paid_hours": (len(worked) - len(meals)) / 2,
        })
    return {
        "day": DAYS[day],
        "stage3_used": use_stage3,
        "stage2": stage2,
        "final_metrics": schedule_metrics(model, result.x),
        "shifts": output,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Optimize breaks for one day of JSON shifts.")
    parser.add_argument("json_file", help="JSON file containing day and shifts")
    parser.add_argument("--stage3", action="store_true", help="allow Stage 3 to change shifts")
    parser.add_argument("--output", help="write JSON to this file instead of stdout")
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = optimize_breaks(args.json_file, use_stage3=args.stage3)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
