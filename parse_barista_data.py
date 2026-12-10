"""
staff : one row per barista
avail : one row per (barista, day, time-block)

Conventions:
    * day d : {0, 1, ... 6}, with d=0 being Monday
    * block h : {1, ... n_d}, each 30 minute-block
    * t_abs : hours since Monday 12am for the START of the block
"""
import re
import warnings
import numpy as np
import pandas as pd
from config import Config

DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
BLOCK = 30  # block duration in minutes

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})\s*([ap]m)", re.I)
_INTERVAL_RE = re.compile(
    r"(Unavailable|Preferred)\s+(\d{1,2}:\d{2}\s*[ap]m)\s*-\s*(\d{1,2}:\d{2}\s*[ap]m)", re.I
)

def _to_minutes(s: str) -> int:
    """
    '4:15pm' -> 975. 11:59pm (and later) is treated as end of day = 1440.
    """
    m = _TIME_RE.fullmatch(s.strip())
    if not m:
        raise ValueError(f"Cannot parse time {s!r}")
    h, mi, ap = int(m[1]), int(m[2]), m[3].lower()
    t = (h % 12 + (12 if ap == "pm" else 0)) * 60 + mi
    return 1440 if t >= 1439 else t

def _parse_cell(cell) -> list[tuple[str, int, int]]:
    """
    'Unavailable 12:00am-3:00pm; Preferred 3:00pm-11:59pm' -> [(kind, start, end), ...]
    """
    if pd.isna(cell) or not str(cell).strip():
        warnings.warn("Empty availability cell treated as open")
        return []
    
    out = []
    for part in str(cell).split(";"):
        part = part.strip()
        low = part.lower()
        if low == "open":
            continue
        if low == "unavailable all day":
            out.append(("Unavailable", 0, 1440))
            continue
        m = _INTERVAL_RE.fullmatch(part)
        if not m:
            raise ValueError(f"Cannot parse availability {part!r} (full cell: {cell!r})")
        out.append((m[1].capitalize(), _to_minutes(m[2]), _to_minutes(m[3])))
    return out

def _fmt(minute: int) -> str:
    m = minute % 1440
    h, mi = divmod(m, 60)
    return f"{(h % 12) or 12}:{mi:02d}{'am' if h < 12 else 'pm'}"

def _day_flags(intervals, starts):
    """
    Availability and preference flag for each block start (minutes) of one day.
 
    Rules
        * Unavailable : a block is unavailable if it overlaps ANY unavailable interval at all
        * Preferred : a block is preferred if >= 15 min of it lies in a preferred interval
        * anything not marked Unavailable is available ("Preferred" is only a bonus)
        * blocks after midnight (12:00-12:30am closing) inherit the 11:30pm block's flags
    """
    n = len(starts)
    avail = np.ones(n, dtype=bool)
    pref = np.zeros(n, dtype=bool)

    for i, m in enumerate(starts):
        if m >= 1440:
            continue
        
        for kind, a, b in intervals:
            overlap = min(m + BLOCK, b) - max(m, a)
            if kind == "Unavailable" and overlap > 0:
                avail[i] = False
            elif kind == "Preferred" and overlap >= BLOCK // 2:
                pref[i] = True
    
    for i, m in enumerate(starts):
        if m >= 1440 and i > 0:
            avail[i], pref[i] = avail[i - 1], pref[i - 1]

    pref &= avail
    return avail, pref

def _parse_hours(raw: str, cfg: Config):
    """
    Return (target R_b, min hours, max hours, bumped?).
    """
    s = str(raw).lower()
    tol, lo_floor = cfg.requested_hours_tol, cfg.min_weekly_hours

    if (m := re.search(r"under\s*(\d+)", s)):
        hi = float(m[1])
        return (lo_floor + hi) / 2, float(lo_floor), hi, False
    
    if (m := re.search(r"(\d+)\s*-\s*(\d+)", s)):
        lo, hi = float(m[1]), float(m[2])
        return (lo + hi) / 2, lo, hi, False
    
    if (m := re.search(r"(\d+)\s*hrs?", s)):
        r, bumped = float(m[1]), False
        if r < lo_floor:
            r, bumped = float(cfg.bump_to), True
        return r, r * (1 - tol), r * (1 + tol), bumped
    
    raise ValueError(f"Cannot parse hours {raw!r}")

def _read_day_table(path, what: str) -> pd.DataFrame:
    """
    Read a 'Time of Day, Monday, ..., Sunday' table.
    Returns a DataFrame indexed by minutes since the business day's midnight (rows after
    12:00am continue past 1440, e.g. 12:30am = 1470), with one column per day.
    """
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    tcol = next((c for c in raw.columns if c.lower().startswith("time")), raw.columns[0])
    missing = [d for d in DAYS if d not in raw.columns]

    if missing:
        raise KeyError(f"{what} ({path}) is missing day columns: {missing}")

    mins, prev, wrap = [], -1, 0
    for s in raw[tcol]:
        m = _to_minutes(str(s))
        if m < prev:    # the clock passed midnight (11:30 PM -> 12:00 AM)
            wrap += 1440
        prev = m
        mins.append(m + wrap)

    if len(set(mins)) != len(mins):
        raise ValueError(f"{what} ({path}) has duplicate time rows")
    
    if any(m % BLOCK for m in mins):
        raise ValueError(f"{what} ({path}) has times that are not on a {BLOCK}-minute boundary")

    vals = raw[DAYS].apply(pd.to_numeric, errors="coerce")
    bad = vals.isna() & raw[DAYS].notna() & (raw[DAYS].astype(str).apply(lambda c: c.str.strip()) != "")
    if bad.any().any():
        r, c = next((i, col) for col in DAYS for i in vals.index[bad[col]])
        raise ValueError(f"{what} ({path}): non-numeric value {raw.loc[r, c]!r} at {raw.loc[r, tcol]} {c}")
    
    vals = vals.fillna(0.0)
    if (vals < 0).any().any():
        raise ValueError(f"{what} ({path}) contains negative values")
    
    vals.index = mins
    return vals.sort_index()

def load_demand(min_baristas_path, min_skill_path, cfg: Config | None = None):
    """
    Build the per-block requirements and the store hours from the two demand tables.

    * open blocks of a day = blocks where the minimum headcount or skill is > 0
    * grid = those blocks plus cfg.prep_blocks before and cfg.cleanup_blocks after
    * n_min / s_min come straight from the tables (0 in prep/cleanup unless raised by
      cfg.prep_cleanup_min_*)
    * n_max / s_max of every block in a day = the largest minimum of that day (+ cfg.max_extra_*)

    Returns (demand DataFrame, store_hours {day: (first_block_start_min, end_min)}).
    """
    cfg = cfg or Config()
    nb = _read_day_table(min_baristas_path, "min-baristas file")
    sk = _read_day_table(min_skill_path, "min-skill file")

    if set(nb.index) != set(sk.index):
        warnings.warn("The two demand files list different times; missing rows are treated as 0")

    idx = sorted(set(nb.index) | set(sk.index))
    nb, sk = nb.reindex(idx).fillna(0.0), sk.reindex(idx).fillna(0.0)

    store_hours, rows = {}, []
    for d, day in enumerate(DAYS):
        active = [m for m in idx if nb.loc[m, day] > 0 or sk.loc[m, day] > 0]
        if not active:
            raise ValueError(f"{day}: both demand files are all zeros, so the store has no open hours")
        
        first, last = min(active), max(active)
        o = first - cfg.prep_blocks * BLOCK
        c = last + BLOCK + cfg.cleanup_blocks * BLOCK
        store_hours[d] = (o, c)
        starts = list(range(o, c, BLOCK))
        n_blocks = len(starts)

        gaps = [m for m in range(first, last + BLOCK, BLOCK) if m not in nb.index]
        if gaps:
            warnings.warn(f"{day}: {len(gaps)} time row(s) between open and close are missing "
                          f"from the demand files (e.g. {_fmt(gaps[0])}); treated as 0")

        n_min = np.array([nb.loc[m, day] if m in nb.index else 0.0 for m in starts])
        s_min = np.array([sk.loc[m, day] if m in sk.index else 0.0 for m in starts])
        edge = np.zeros(n_blocks, dtype=bool)
        edge[:cfg.prep_blocks] = True

        if cfg.cleanup_blocks:
            edge[-cfg.cleanup_blocks:] = True

        n_min[edge] = np.maximum(n_min[edge], cfg.prep_cleanup_min_baristas)
        s_min[edge] = np.maximum(s_min[edge], cfg.prep_cleanup_min_skill)

        n_max = n_min.max() + cfg.max_extra_baristas
        s_max = s_min.max() + cfg.max_extra_skill
        for i, m in enumerate(starts):
            rows.append(dict(day=d, day_name=day, h=i + 1, start_min=m, time=_fmt(m),
                             n_min=n_min[i], n_max=n_max, s_min=s_min[i], s_max=s_max))
            
    return pd.DataFrame(rows), store_hours

def load_inputs(staff_path, min_baristas_path, min_skill_path, cfg: Config | None = None):
    """
    Load all three CSV files. Returns (staff, avail, demand).
    """
    cfg = cfg or Config()
    demand, store_hours = load_demand(min_baristas_path, min_skill_path, cfg)

    raw = pd.read_csv(staff_path)
    missing = [c for c in ["Barista ID", "Hours per week", "Skill level", *DAYS] if c not in raw.columns]
    if missing:
        raise KeyError(f"CSV is missing columns: {missing}")
 
    staff_rows, avail_rows = [], []
    for _, r in raw.iterrows():
        bid = r["Barista ID"]
 
        skill = int(re.match(r"\s*(\d+)", str(r["Skill level"]))[1])

        target, lo, hi, bumped = _parse_hours(r["Hours per week"], cfg)
        staff_rows.append(dict(barista_id=bid, skill_raw=r["Skill level"], skill=skill,
                               req_raw=r["Hours per week"], req_target=target,
                               req_min=round(lo, 2), req_max=round(hi, 2), bumped=bumped))
 
        for d, day in enumerate(DAYS):
            o, c = store_hours[d]
            starts = list(range(o, c, BLOCK))
            avail, pref = _day_flags(_parse_cell(r[day]), starts)
            for i, m in enumerate(starts):
                avail_rows.append(dict(barista_id=bid, day=d, day_name=day, h=i + 1, start_min=m,
                                       time=_fmt(m), t_abs=24 * d + m / 60,
                                       available=int(avail[i]), preferred=int(pref[i])))
 
    staff = pd.DataFrame(staff_rows)
    avail = pd.DataFrame(avail_rows)
    return staff, avail, demand

def availability_dict(avail: pd.DataFrame) -> dict:
    """
    {(barista_id, d, h): 0/1};  A_bdh parameter
    """
    return {(b, d, h): a for b, d, h, a in
            avail[["barista_id", "day", "h", "available"]].itertuples(index=False)}

def preferred_dict(avail: pd.DataFrame) -> dict:
    return {(b, d, h): p for b, d, h, p in
            avail[["barista_id", "day", "h", "preferred"]].itertuples(index=False)}

def show_week(avail: pd.DataFrame, barista_id: str) -> pd.DataFrame:
    """
    Readable grid for one barista:
    rows = time, cols = days; '.' avail, 'P' preferred, 'X' unavailable, blank = closed.
    """
    a = avail[avail.barista_id == barista_id].copy()
    a["sym"] = np.where(a.available == 0, "X", np.where(a.preferred == 1, "P", "."))
    grid = a.pivot(index="h", columns="day_name", values="sym")[DAYS].fillna(" ")
    longest = a[a.day == a.groupby("day").h.max().idxmax()].sort_values("h")
    grid.index = longest["time"].values
    return grid

def capacity_report(staff: pd.DataFrame, avail: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """
    Upper bound on paid hours each barista could possibly work given availability
    (longest available run per day, shift cap, <=6 days, <=40h, meal break unpaid).
    Ignores the 12h rest rule, so if bound < req_min the hours rule is definitely infeasible.
    """
    cfg = cfg or Config()
    rows = []
    for b, g in avail.groupby("barista_id"):
        per_day = []
        for _, gd in g.sort_values(["day", "h"]).groupby("day"):
            best = run = 0
            for a in gd.available:
                run = run + 1 if a else 0
                best = max(best, run)
            
            L = min(best, cfg.max_shift_blocks)
            per_day.append(0.0 if L < cfg.min_shift_blocks else L / 2 - (0.5 if L > 10 else 0.0))

        cap = min(sum(sorted(per_day, reverse=True)[:cfg.max_work_days]), cfg.max_weekly_hours)
        rows.append(dict(barista_id=b, max_paid_hours=cap, days_workable=sum(x > 0 for x in per_day),
                         avail_blocks=int(g.available.sum())))
        
    rep = staff.merge(pd.DataFrame(rows), on="barista_id")
    rep["hours_ok"] = rep.max_paid_hours >= rep.req_min

    return rep[["barista_id", "skill", "req_raw", "req_min", "req_max",
                "max_paid_hours", "days_workable", "hours_ok"]]

if __name__ == "__main__":
    import sys
 
    path = sys.argv[1] if len(sys.argv) > 1 else "barista_data.csv"
    nb_path = sys.argv[2] if len(sys.argv) > 2 else "min_barista_data.csv"
    sk_path = sys.argv[3] if len(sys.argv) > 3 else "min_skill_data.csv"
    cfg = Config()
    staff, avail, demand = load_inputs(path, nb_path, sk_path, cfg)
    pd.set_option("display.width", 200)

    print(staff, "\n")
    print(f"{len(avail)} availability rows "
          f"({avail.barista_id.nunique()} baristas, blocks per day: "
          f"{avail[avail.barista_id == avail.barista_id.iloc[0]].groupby('day_name').size()[DAYS].tolist()})\n")
    
    print(capacity_report(staff, avail, cfg), "\n")
    print(show_week(avail, staff.barista_id.iloc[3]))
    print("\nDemand (first rows of Monday and Friday):")
    print(demand[demand.day.isin([0, 4])].groupby("day").head(6).to_string(index=False))
    print(demand.groupby("day_name")[["n_max", "s_max"]].first().loc[DAYS])