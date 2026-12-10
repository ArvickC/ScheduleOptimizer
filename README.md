# Schedule Optimizer
> Arvick Chandnani, Kosuke Ejiri, Hrishik Madhav

Builds a weekly schedule of barista shifts, with fixed rest and meal breaks, in 30-minute blocks. It uses mixed-integer linear programming (MILP) solved with HiGHS. The schedule:

- covers the cafe's staffing minimums as well as possible  
- follows Washington State's meal and rest break law  
- respects availability and requested hours  
- uses as few paid hours as is practical

Coverage targets are soft: when a target can't be met, the shortfall is penalized and reported block by block, so a run always returns a schedule. Legal and policy rules are hard.

## Full Quick start

```sh
pip install numpy pandas scipy openpyxl highspy
python3 solve.py --show-config     # print every setting in use
python3 solve.py                   # full run, about 15 minutes
```

All settings live in `config.py`.

```sh
python3 solve.py --stage1-only                                 # choose shifts only
python3 solve.py --breaks-only schedule_out/stage1_shifts.csv  # place breaks on saved shifts
python3 solve.py --repair schedule_out/stage1_shifts.csv       # saved shifts -> Stage 2 -> Stage 3
python3 parse_barista_data.py                                  # check how the inputs were read
```

### Integration Quick Start

Save a file such as `day.json`:

```json
{
  "day": "Monday",
  "shifts": [
    {"barista_id": "QB-4049-734959", "start": "7:00am", "end": "3:00pm"},
    {"barista_id": "QB-7034-531334", "start": "8:00am", "end": "3:30pm"}
  ]
}
```

```sh
python3 breaks_api.py day.json                    # Stage 2; JSON on stdout
python3 breaks_api.py day.json --stage3           # Stage 2, then Stage 3 repair (can change shift-times)
python3 breaks_api.py day.json --output plan.json # save the result
```

Python callers can use `optimize_breaks("day.json", use_stage3=False, cfg=None)` from
`breaks_api`. It returns a dictionary; `cfg` can be a `Config` with alternate CSV paths or
solver settings. The default paths are relative to the current working directory. Input times
must be on half-hour boundaries and use 12-hour notation. Each ID must occur once in the
staff CSV and be available for its shift. Only the listed baristas are considered; their
skills and availability and the selected day's coverage targets come from the configured CSVs.

Stage 2 fixes the supplied shifts. Opting into Stage 3 can move, shorten, extend or remove
those shifts within each barista's availability; a removed shift has null start and end.
The output includes rest and meal start/end times, paid hours, coverage metrics, and Stage 2's
solver message and relative gap. The time limit or configured gap can stop Stage 2 before
an exact optimum; Stage 3 is a heuristic and has no global optimality certificate.

This is a **single-day** optimization: weekly requested-hour minimums and targets and the
weekly labor budget are not applied, and cross-day rest and remaining weekly hours cannot be
verified. The configured weekly maximum and each barista's requested maximum still bound the
hours in this one day. Check the result against the rest of the weekly schedule, especially
after Stage 3 changes shifts. Coverage minimums are soft, but the existing headcount and skill
caps remain hard and can make the supplied shifts infeasible.

**Other modes:**

- `break_aware_stage1 = True` makes Stage 1 use the full model with breaks. It's more accurate but much slower: one-day windows need about 15 s instead of under 1 s, so it needs larger time settings.  
- `single_stage = True` solves the whole model at once, within `time_limit`. It's slow, and is mainly used to get a lower bound on the true optimum (see `benchmark.py bound`).

## Rules the schedule follows

### Washington State break law (WAC 296-126-092)

| Rule | How the model applies it |
| :---- | :---- |
| Paid rest break of at least 10 minutes for every 4 hours worked | Each rest lasts `rest_minutes` (10) and is taken in the **first 10 minutes** of a 30-minute block, shown as for example "3:30pm-3:40pm". Shifts of 4–6.5 h get **one** rest; 7–8 h get **two** (more than the minimum). |
| No more than 3 hours of work without a rest break | Any 7 consecutive blocks must contain a rest or meal block. After a rest block, at most 5 more full blocks may follow before the next break or the end of the shift, because the last 20 minutes of the rest block already count as work. |
| Rest breaks near the midpoint of the work period | Soft: `w_break` pulls a single rest toward the middle of the shift and two rests toward its quarter points. |
| A meal of at least 30 minutes for shifts over 5 hours | Shifts over 5 h get one **unpaid** 30-minute meal block. That assumes the barista is fully relieved of duty; an on-duty meal would have to be paid. |
| The meal starts between hour 2 and hour 5 | The meal block starts 2–5 h after the shift starts. |
| No more than 5 consecutive hours without a meal | At most 5 h of work after the meal. |

### Scheduling policies (not required by law)

- One continuous shift per barista per day, 4–8 h (`min_shift_blocks`, `max_shift_blocks`).  
- Breaks lie inside the shift, never in its first or last block, and never back to back.  
- At least `min_rest_hours` (12) between shifts on consecutive days, including Sunday to the following Monday (`cyclic_week`), because the weekly schedule repeats.  
- At most `max_work_days` (6) days and `max_weekly_hours` (40) paid hours per week, and never more than the barista's requested maximum.  
- Baristas are never scheduled outside their availability.  
- Optional: total weekly paid hours at most `max_total_paid_hours` (a labor budget).

### Coverage targets (soft: shortfalls are penalized and reported)

| Target | Penalty |
| :---- | :---- |
| Minimum headcount on the floor | `w_headcount` per person short per block |
| Minimum total skill on the floor (sum of skill levels) | `w_skill` per skill point short per block |
| At least one experienced barista (skill ≥ 3: lead or coach) on the floor | `w_experienced` per block without one |
| At most `kappa` (1) trainees per non-trainee, both counted on the floor | `w_trainee` per extra trainee per block |

## Objective and weights

The model minimizes:

```
paid hours
+ w_headcount, w_skill, w_experienced, w_trainee  x  coverage shortfalls
+ w_hours_short  x  hours below each barista's requested minimum
+ w_hours_dev    x  hours away from each barista's target
+ w_shift        x  number of shifts
+ w_break        x  break distance from its ideal position (Stage 2)
- w_preferred    x  blocks worked in preferred time
```

A paid hour costs 1, so one barista in one block costs 0.5. Objective values are weighted scores, not dollars.

| Weight | Default | Raising it | Lowering it |
| :---- | :---- | :---- | :---- |
| `w_headcount` | 100 per person short per block | Fewer understaffed blocks | Accepts people-gaps to save hours |
| `w_skill` | 1 per skill point short per block | More hours spent chasing skill; favors high-skill staff | Skill matters less. About 0.05 makes it a pure tiebreaker that never adds hours |
| `w_experienced` | 100 per block without a lead or coach | Leads' and coaches' breaks get staggered | Other coverage gets priority |
| `w_trainee` | 100 per extra trainee per block | Trainees kept with a mentor on the floor | Allows a trainee to be alone briefly |
| `w_hours_short` | 15 per hour below a requested minimum | Requested minimums protected, at a cost in coverage | More freedom to cut someone's hours |
| `w_hours_dev` | 0.5 per hour away from target | At 1 or more, everyone is pushed up to their target hours | Below 1, hours above minimums cost something, and extra hours go first to whoever is furthest below target |
| `w_shift` | 1 per shift | Fewer, longer shifts; fewer workdays per person | More 4-hour shifts that fit peaks |
| `w_break` | 0.05 per block off target | Breaks nearer the shift midpoint, at a cost of more gaps | Breaks go wherever coverage is best |
| `w_preferred` | 0.02 reward per preferred block | Keep below 0.5: above that, preferred hours cost nothing and the model pads them | Only a tiebreaker |

**Reading the weights:**

- **Coverage nearly always wins over hours.** One half-hour block short of one person costs as much as 100 paid hours, and the cheapest fix, a new 4-hour shift, costs about 5\. So any coverage weight above about 10 means "cover it if anyone is available."  
- **At `w_skill` \= 1, skill still adds hours.** A trainee in a skill-short block saves 1 point against 0.5 in pay, and a coach saves up to 4\.  
- **To control total hours directly, use `max_total_paid_hours`** rather than weights.

## Inputs

| Default file | One row per | Required columns |
| :---- | :---- | :---- |
| `barista_data.csv` | Barista | `Barista ID`, `Hours per week`, `Skill level`, `Monday` through `Sunday` |
| `min_barista_data.csv` | Half-hour time | `Time of Day`, `Monday` through `Sunday`: minimum floor headcount |
| `min_skill_data.csv` | Half-hour time | `Time of Day`, `Monday` through `Sunday`: minimum floor skill total |

### Requested hours, skill and availability

- **Hour ranges** such as `18-24 hrs` give minimum 18, maximum 24 and target 21\. They are not widened.  
- **Single values** such as `24 hrs` get ±`requested_hours_tol` (15%): minimum 20.4, maximum 27.6, target 24\.  
- **A single request below `min_weekly_hours` (16)** is raised to `bump_to` (18) before the tolerance is applied. So `5 hrs` and `8 hrs` both become target 18, with range 15.3–20.7.  
- **`Under 18 hrs`** becomes minimum 16 (`min_weekly_hours`), maximum 18 and target 17\.  
- Extra text after a number is ignored: "16 hrs (or 2 days a week)" is read as 16 hours.  
- **Skill** begins with a number: 1 trainee, 2 basic barista, 3 lead, 4 coach. Following text is accepted.  
- **Availability** accepts `Open`, `Unavailable all day`, and semicolon-separated intervals such as `Unavailable 12:00am-3:00pm; Preferred 3:00pm-11:59pm`.  
  - A block that overlaps any unavailable interval is unavailable.  
  - At least 15 minutes of preferred overlap marks a block preferred. Preferred time is a reward, not a requirement.  
  - Empty cells are treated as open, with a warning.  
  - Blocks after midnight inherit the preceding block's flags.

### Demand grids and opening hours

- Times must lie on 30-minute boundaries. Rows after midnight belong to the preceding business day. Both demand files need all seven day columns.  
- Each day's open span runs from its first to its last block with positive headcount or skill demand. The loader adds `prep_blocks` (2, so 1 hour) before it and `cleanup_blocks` (1) after it.  
- A day with no positive demand in either file is rejected. Zero-demand blocks inside the span stay in the grid.  
- Prep and cleanup minimums are raised to `prep_cleanup_min_baristas` (1) and `prep_cleanup_min_skill` (3).  
- The experienced-barista target applies in every modeled block, prep and cleanup included.

## Configuration reference

`python3 solve.py --show-config` prints the values in use and marks any that differ from the defaults.

**Files**

| Setting | Default | Meaning |
| :---- | :---- | :---- |
| `staff_file` | `barista_data.csv` | Barista requests, skill and availability |
| `min_barista_file` | `min_barista_data.csv` | Minimum floor headcount |
| `min_skill_file` | `min_skill_data.csv` | Minimum floor skill total |
| `outdir` | `schedule_out` | Output folder |

**Opening hours and caps**

| Setting | Default | Meaning |
| :---- | :---- | :---- |
| `prep_blocks` | 2 | Half-hour blocks before the first open block |
| `cleanup_blocks` | 1 | Half-hour blocks after the last open block |
| `prep_cleanup_min_baristas` | 1 | Headcount floor in prep and cleanup blocks |
| `prep_cleanup_min_skill` | 3 | Skill floor in prep and cleanup blocks |
| `max_extra_baristas` | 1 | Extra people allowed above the day's largest headcount minimum (break cover) |
| `max_extra_skill` | 0 | Extra skill allowed above the day's largest skill minimum |

**Shifts, breaks and staffing**

| Setting | Default | Meaning |
| :---- | :---- | :---- |
| `min_shift_blocks` | 8 | Shortest shift: 4 h |
| `max_shift_blocks` | 16 | Longest shift: 8 h. The break rules support at most 16 |
| `max_work_days` | 6 | Most days per barista per week |
| `max_weekly_hours` | 40 | Most paid hours per barista per week; also capped by each barista's requested maximum |
| `min_rest_hours` | 12 | Hours from the end of one shift to the next day's start |
| `cyclic_week` | True | Also apply `min_rest_hours` from Sunday to the next Monday |
| `rest_minutes` | 10 | Rest-break length, taken at the start of its block |
| `kappa` | 1 | Most trainees on the floor per non-trainee on the floor |
| `senior_above` | 2 | "Experienced" means skill above this (3 and 4\) |
| `mentor_above` | 1 | "Non-trainee" means skill above this (2–4). Trainees are skill 1 |
| `max_total_paid_hours` | None | Optional weekly labor budget across all baristas |

**Requested hours:** `min_weekly_hours` 16, `bump_to` 18, `requested_hours_tol` 0.15 (see [Inputs](#inputs)).

**Weights:** see [Objective and weights](#objective-and-weights).

**Search and solver**

| Setting | Default | Meaning |
| :---- | :---- | :---- |
| `break_aware_stage1` | False | True: Stage 1 also places breaks (much slower) |
| `passes` | 5 | Most Stage 1 passes; pass *k* frees *k*\-day windows |
| `min_passes` | 5 | Passes always run before early stopping is allowed |
| `seed_time` | 30 | Seconds for the initial whole-week solve |
| `per_solve_per_day` | 4 | Seconds per free day in a window |
| `per_solve_max` | 30 | Cap per window solve |
| `per_solve_min` | 0.1 | Floor per window solve |
| `first_pass_min` | 10 | Minimum seconds per window in pass 1 |
| `polish_time` | 60 | Final whole-week solve from the best schedule (needs `highspy`) |
| `time_limit` | 600 | Stage 1 budget in seconds; the solve limit in single-stage mode |
| `time_limit2` | 60 | Stage 2 limit in seconds |
| `stage3_time` | 480 | Seconds for Stage 3's windows; 0 turns Stage 3 off |
| `stage3_per_window` | 25 | Seconds per Stage 3 window solve |
| `stage3_abs_gap` | 10 | Stage 3 solves stop within this many objective points |
| `stage3_donors` | 2 | Donor days tried with each short day |
| `stage3_barista_group` | 3 | Baristas freed together in a barista window; 0 \= no barista windows |
| `stage3_polish_time` | 0 | Whole-week solve after the windows; 0 \= none (found nothing at 60 s in testing) |
| `cap_diag_warn` | 5 | Cap diagnostic: suggest raising `max_extra_baristas` at this many short blocks at the cap |
| `gap` | 0.01 | Relative optimality gap; neighborhood solves use twice this |
| `single_stage` | False | Solve shifts and breaks together |
| `solver` | `highspy` | `highspy` (warm starts) or `scipy` (`scipy.optimize.milp`, no warm starts). Falls back to SciPy if `highspy` is missing or fails |
| `solve_watchdog` | True | Run each `highspy` solve as a stoppable process |
| `quiet` | True | Hide HiGHS's own log |

A solve's time limit is a maximum, not a fixed duration: many solves finish sooner. Total command time also includes loading, model building and writing files.

## Outputs

Files are written to `outdir`. Files with the same names are overwritten; unrelated older files are not removed.

| File | Contents |
| :---- | :---- |
| `stage1_shifts.csv` | Provisional Stage 1 shifts and paid hours, assuming the unpaid meal. Not a validated schedule |
| `shifts.csv` | Final shifts with rest breaks (e.g. "3:30pm-3:40pm"), meal break and paid hours |
| `schedule_long.csv` | One row per scheduled block, with status `WORK`, `REST` or `MEAL` |
| `schedule.xlsx` | The shift table plus a grid per day: `W` work, `r` rest window, `M` meal |
| `grid_<day>.csv` | Daily grids, written instead of the spreadsheet if `openpyxl` is missing |
| `stage1_slack_details.csv`, `stage1_slack_summary.csv` | Stage 1 shortages and hour deviations |
| `stage2_slack_details.csv`, `stage2_slack_summary.csv` | Stage 2 shortages, before Stage 3 (written when Stage 3 runs) |
| `stage3_summary.csv` | Stage 2 vs Stage 3: objective, shortages, hours, short blocks and short blocks at the cap, plus the change |
| `stage3_windows.csv` | One row per Stage 3 window (days, baristas, or the whole-week polish): the shortage it targets, objective before and found, improved or not, seconds |
| `final_slack_details.csv`, `final_slack_summary.csv` | Final shortages and hour deviations |
| `manager_summary.csv` | One-row summary of the run (below) |

**Slack files.** Each row is one positive shortage or deviation:

- `type`: for example `headcount_shortage` or `headcount_shortage_rest_window`  
- `amount`: people, skill points or hours  
- `duration_hours`: how long that part of the block lasts  
- `amount_hours = amount × duration_hours`: person-hours or skill-point-hours  
- `weight` and `objective_penalty`

### Reading `manager_summary.csv`

- **Schedule:**  
  - `total_paid_hours`, `total_shifts`, `employees_scheduled`, `employees_with_zero_hours`  
  - `hard_rule_violations`, plus `rule_check_scope` and `schedule_status`  
- **Coverage:**  
  - `headcount_shortage_entries` (half-hour blocks with any headcount shortage), `headcount_shortage_person_hours`, `worst_headcount_shortage`  
  - `skill_shortage_entries`, `skill_shortage_point_hours`  
  - `experienced_shortage_entries`, `experienced_shortage_person_hours`  
  - `trainee_without_mentor_entries`, `trainee_without_mentor_person_hours`  
  - `coverage_problem_blocks`: distinct blocks with any shortage  
- **Hours:** `minimum_hours_shortfall_total`, `employees_below_minimum`, `largest_employee_shortfall_hours`, `target_hours_deviation_total`.  
- **Solver:**  
  - stage runtimes and solver calls, `passes_started` and `passes_completed`  
  - `stage1_objective`, `stage2_objective` and `final_objective`  
  - Stage 3: `stage3_runtime_seconds`, `stage3_solver_calls`, `stage3_windows`, `stage3_improvements`, `stage3_objective`, `stage2_headcount_shortage_person_hours` (before Stage 3\) and `short_blocks_at_cap`  
  - gaps and bounds, each labeled with its scope:  
    - `stage2_gap_percent` and `stage2_dual_bound` cover break placement only, with the shifts fixed.  
    - `overall_gap_percent`, `overall_dual_bound` and `overall_abs_gap` are filled only for single-stage runs. They're the proven lower bound on the whole problem and the distance from it.  
  - `optimality_scope` says which applies. When Stage 3 improves the schedule, the final schedule is a heuristic result ("Neighborhood heuristic; no global certificate") and the Stage 2 gap fields are left empty; Stage 2's numbers are in `stage3_summary.csv`.

## Choosing a weekly budget

The paper's results are the four runs below. Every run had 0 rule violations and nobody at zero hours.

| Weekly budget | Paid hours | Headcount short (person-h) | No lead (person-h) | Skill short (point-h) | Hours below requested minimums | Shifts |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 339 | 339.0 | 51.2 | 4.3 | 311 | 76.2 (12 baristas) | 61 |
| 370 | 370.0 | 22.2 | 3.7 | 276 | 44.3 (14 baristas) | 68 |
| 400 | 400.0 | 8.0 | 6.0 | 252 | 15.7 (9 baristas) | 74 |
| None | 476.5 | 0.0 | 4.8 | 118 | 2.8 (2 baristas) | 82 |

**The suggested schedule is the 400-hour run**. Every headcount gap left in it is a 10-minute rest-window dip.

## Stage 3 results

What Stage 3 changed in the final runs (Stage 2 → final, from each run's `stage3_summary.csv`; hours below minimums with the number of baristas below and the largest shortfall):

| Budget | Paid hours | Headcount short (person-h) | No lead (person-h) | Skill short (point-h) | Hours below requested minimums | Shifts | Objective |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 339 h | 339.0 → 339.0 | 53.0 → 51.2 | 8.8 → 4.3 | 345 → 311 | 61.0 → 76.2 (12; largest 20.5) | 61 | 14,427 → 13,332 |
| 370 h | 370.0 → 370.0 | 28.2 → 22.2 | 9.8 → 3.7 | 307 → 276 | 25.3 → 44.3 (14; largest 14.5) | 68 | 9,173 → 6,871 |
| 400 h | 400.0 → 400.0 | 11.3 → 8.0 | 9.3 → 6.0 | 260 → 252 | 3.4 → 15.7 (9; largest 3.8) | 74 | 5,202 → 4,077 |
| No budget | 458.0 → 476.5 | 3.5 → 0.0 | 6.2 → 4.8 | 146 → 118 | 2.3 → 2.8 (2; largest 1.8) | 82 | 2,850 → 1,832 |

- **Stage 3 lowered headcount gaps at every budget,** and with no budget it removed them entirely (using 18.5 more hours).  
- **Under a budget it trades requested hours for coverage:** hours can only be moved, not added, so more baristas end up below their requested minimum, mostly trainees. At 400 h nobody is more than 3.8 h short. That follows the weights (`w_hours_short` 15 per hour against `w_headcount` 100 per person-block); raise `w_hours_short` to protect requested minimums more.  
- A full run takes about 15 minutes: Stage 1 about 7 minutes, Stage 2 a few seconds, Stage 3 about 8 minutes.

## Known limitations

- **Stage 1 doesn't see breaks.** It picks shifts as if everyone works their whole shift, so break gaps only appear in Stage 2\. Stage 3 repairs much of this afterwards (see [Stage 3 results](#stage-3-results)), but it searches a few days or a few baristas at a time, and gains less when a tight weekly budget leaves no hours to add. `break_aware_stage1 = True` exists but is too slow at the default time settings. A possible next step is a meal-aware Stage 1\.  
- **There's no global optimality certificate** for the three-stage search. The 60-minute bound run shows the final no-budget schedule is within 1,050 objective points of the optimum, but the bound is loose.  
- **Rest breaks are fixed to the start of their block,** which is conservative.  

## Files and dependencies

Requires Python 3.10 or later, `numpy`, `pandas`, `scipy` (1.9 or later) and `highspy`, plus `openpyxl` for `.xlsx` output and for reading `.xlsx` schedules.

| File | Role |
| :---- | :---- |
| `solve.py` | Models, Stage 1 search, Stage 2, Stage 3 repair, independent checks, outputs, command line |
| `highs_worker.py` | Runs one HiGHS solve in its own process (the watchdog); also used in-process |
| `parse_barista_data.py` | Reads requests, availability and the demand grids |
| `config.py` | All settings, with validation and `--show-config` display |
| `manager_summary.py` | Writes `manager_summary.csv` |

`--breaks-only` accepts `shifts.csv`, `stage1_shifts.csv`, `schedule_long.csv`, or the `Shifts` sheet of a schedule spreadsheet. A hand-edited shift file needs `barista_id`, `day_name` (or `day`), `start` and `end`, and IDs must match the staff file. Existing breaks in it are ignored and recomputed. Breaks-only runs can't move shifts or add hours; use `--repair` (Stage 2 \+ Stage 3 from the same file) or rerun Stage 1 for different shifts.
