from __future__ import annotations

import difflib
import json
from dataclasses import MISSING, dataclass, fields

@dataclass
class Config:
    staff_file: str = 'barista_data.csv'            # path to barista data file
    min_barista_file: str = 'min_barista_data.csv'  # path to minimum barista data file
    min_skill_file: str = 'min_skill_data.csv'      # path to minimum skill data file
    outdir: str = 'schedule_out'                    # output directory

    # The open hours of each day are read from the two demand files: a block with a non-zero
    # requirement is "open". The prep and cleanup blocks are added around it.
    prep_blocks: int = 2                # 30-min blocks scheduled before the first open block
    cleanup_blocks: int = 1             # 30-min blocks scheduled after the last open block
    prep_cleanup_min_baristas: int = 1  # minimum floor headcount in prep/cleanup blocks
    prep_cleanup_min_skill: int = 3     # minimum floor skill in prep/cleanup blocks

    # The maximum headcount / skill allowed in ANY block of a day is that day's largest minimum
    # (e.g. Friday: 6 people, 16 skill) plus the extras below.
    max_extra_baristas: int = 1     # extra people allowed above the day's largest minimum (break cover)
    max_extra_skill: int = 0        # extra skill allowed above the day's largest minimum

    min_shift_blocks: int = 8       # shortest shift (8 blocks = 4 h)
    max_shift_blocks: int = 16      # longest shift (16 blocks = 8 h; break rules support <= 16)
    max_work_days: int = 6          # most workdays per barista per week
    max_weekly_hours: float = 40.0  # most paid hours per barista per week
    min_rest_hours: float = 12.0    # rest between the end of one shift and the next day's start
    cyclic_week: bool = True        # also require min_rest_hours from Sunday to the next Monday
    kappa: float = 1.0              # most trainees on the floor per non-trainee on the floor
    senior_above: int = 2           # "experienced" = skill above this (3 = Lead, 4 = Coach)
    mentor_above: int = 1           # "non-trainee" = skill above this (2, 3, 4)

    # Paid rest breaks last rest_minutes and are taken at the START of their 30-min block
    # (e.g. 3:30-3:40pm); the barista is on the floor for the rest of that block.
    rest_minutes: int = 10

    # Optional weekly labor budget: total paid hours across all baristas (None = no budget).
    max_total_paid_hours: float | None = None

    min_weekly_hours: float = 16.0        # floor used for "Under X hrs" requests
    bump_to: float = 18.0                 # a single request below min_weekly_hours is raised to this
    requested_hours_tol: float = 0.15     # +/- tolerance on single values like "24 hrs"

    w_headcount: float = 100.0            # per person short per block                (paper: M)
    w_skill: float = 1.0                  # per skill point short per block; low = tiebreaker (option D)
    w_experienced: float = 100.0          # per block with no experienced barista     (paper: M)
    w_trainee: float = 100.0              # per trainee on the floor beyond kappa per mentor, per block
    w_hours_dev: float = 0.5              # per hour away from requested target       (paper: gamma)
    w_hours_short: float = 15.0           # per hour below requested minimum          (paper: Lambda)
    w_shift: float = 1.0                  # per shift scheduled (fewer shift swaps)   (paper: mu)
    w_break: float = 0.05                 # per block a break is off its target       (paper: lambda)
    w_preferred: float = 0.02             # reward per block worked in preferred time (paper: beta)

    # Stage 1 search. The free window grows by one day per pass (1, 2, 3, ... days).
    break_aware_stage1: bool = False      # True = stage 1 also places breaks (needs ~15 s per day window)
    passes: int = 5                       # maximum Stage 1 neighborhood passes
    min_passes: int = 5                   # never stop early before this many passes
    seed_time: float = 30.0               # seconds for the initial whole-week solve
    per_solve_per_day: float = 4.0        # neighborhood allowance per free day in the window
    per_solve_max: float = 30.0           # maximum seconds per neighborhood solve
    per_solve_min: float = 0.1            # minimum calculated allowance per solve
    first_pass_min: float = 10.0          # pass 1 windows get at least this long: filling a day from
                                          # the near-empty seed takes ~1-4 s, and solves stop early when done
    polish_time: float = 60.0             # final whole-week solve from the best schedule (warm starts only)

    time_limit: float = 600.0             # seconds for stage 1 (seed + neighborhoods + polish)
    time_limit2: float = 60.0             # seconds for stage 2 (break placement)

    # Stage 3 (break-aware repair): after Stage 2, re-solve the full model (shifts AND breaks)
    # one day window at a time, starting from the Stage 2 schedule and keeping only improvements.
    # Windows: every short day alone (largest shortage penalty first), then groups of baristas
    # (their whole week), then each short day paired with a donor day (spare coverage) or a
    # neighbouring day; then a whole-week polish. See README "How it works".
    stage3_time: float = 480.0            # seconds for stage 3's windows; 0 = stage 3 off
    stage3_per_window: float = 25.0       # seconds per window solve
    stage3_abs_gap: float = 10.0          # stop a window solve within this many objective points
                                          # (closing one 10-min rest-window gap is worth ~33)
    stage3_donors: int = 2                # donor days tried with each short day
    stage3_barista_group: int = 3         # baristas freed together in a barista window (0 = none)
    stage3_polish_time: float = 0.0       # whole-week solve after the windows (0 = none; found
                                          # nothing in 4 test runs at 60 s, so off by default)
    cap_diag_warn: int = 5                # cap diagnostic: suggest max_extra_baristas + 1 when at
                                          # least this many short blocks are already at the cap
    gap: float = 0.01                     # stop when within this relative gap of the best bound
    single_stage: bool = False            # solve everything at once instead of two stages (slow)
    solver: str = 'highspy'               # 'highspy' (warm starts; falls back if missing) or 'scipy'
    solve_watchdog: bool = True           # run each highspy solve in its own process (highs_worker.py)
                                          # and stop it if it runs well past its time limit
    quiet: bool = True

    def validate(self) -> "Config":
        if not 1 <= self.min_shift_blocks <= self.max_shift_blocks <= 16:
            raise ValueError("need 1 <= min_shift_blocks <= max_shift_blocks <= 16 "
                             "(the rest/meal break rules in the model only cover shifts up to 8 h)")
        if self.prep_blocks < 0 or self.cleanup_blocks < 0:
            raise ValueError("prep_blocks and cleanup_blocks must be >= 0")
        if self.max_work_days < 1 or self.max_weekly_hours <= 0:
            raise ValueError("max_work_days and max_weekly_hours must be positive")
        if not 1 <= self.rest_minutes <= 30:
            raise ValueError("rest_minutes must be between 1 and 30 (one 30-min block)")
        if self.max_total_paid_hours is not None and self.max_total_paid_hours <= 0:
            raise ValueError("max_total_paid_hours must be positive or None")
        if self.gap < 0:
            raise ValueError("gap must be >= 0")
        if self.passes < 1 or self.min_passes < 1:
            raise ValueError("passes and min_passes must be >= 1")

        if not 0 < self.per_solve_min <= self.per_solve_max:
            raise ValueError(
                "need 0 < per_solve_min <= per_solve_max"
            )
        if self.per_solve_per_day <= 0 or self.seed_time <= 0 or self.polish_time < 0:
            raise ValueError("per_solve_per_day and seed_time must be positive; polish_time >= 0")
        if self.first_pass_min < 0:
            raise ValueError("first_pass_min must be >= 0")

        if self.time_limit <= 0 or self.time_limit2 <= 0:
            raise ValueError("time_limit and time_limit2 must be positive")
        if self.stage3_time < 0 or self.stage3_per_window <= 0 or self.stage3_abs_gap < 0:
            raise ValueError("need stage3_time >= 0, stage3_per_window > 0, stage3_abs_gap >= 0")
        if self.stage3_donors < 0 or self.stage3_barista_group < 0 or self.stage3_polish_time < 0:
            raise ValueError("stage3_donors, stage3_barista_group and stage3_polish_time must be >= 0")
        if self.solver not in ("highspy", "scipy"):
            raise ValueError("solver must be 'highspy' or 'scipy'")

        return self

    def show(self) -> str:
        default = Config()
        rows = []
        for f in fields(self):
            v, d = getattr(self, f.name), getattr(default, f.name)
            rows.append(f"  {f.name:<28}{v!r:<22}{'' if v == d else f'(default {d!r})'}")
        return "\n".join(rows)
