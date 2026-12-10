import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds, OptimizeResult
from scipy.sparse import csr_array, csc_array

try:                        # HiGHS's own Python API: same solver as scipy, plus warm starts
    import highspy
    from highs_worker import run_highs
except ImportError:
    highspy = None

WORKER = Path(__file__).with_name("highs_worker.py")   # runs one solve in its own process

from config import Config
from manager_summary import write_manager_summary
from parse_barista_data import (DAYS, BLOCK, _fmt, availability_dict, load_inputs,
                                preferred_dict, _to_minutes)

INF = np.inf    # infinity

# coverage slack variables: plain name = the part of a block outside the rest window,
# name + "r" = the rest window (the first rest_minutes of the block, when rest breaks are taken)
SLACK_NAMES = ("sN", "sNr", "sS", "sSr", "sE", "sEr", "sT", "sTr")   # sT: trainees without a mentor

class Builder:
    def __init__(self, solver="scipy", watchdog=True):
        self.idx, self.lo, self.hi, self.integ, self.cost = {}, [], [], [], []
        self.r, self.c, self.v, self.lb, self.ub, self.names = [], [], [], [], [], []
        self.solver_calls = 0
        self.solve_seconds = 0.0
        self.passes_completed = 0
        self.passes_started = 0
        self.solver = solver
        self.watchdog = watchdog and WORKER.exists()   # highspy solves in a stoppable process
        self.slack_hours = {}   # hours of a block each coverage slack variable stands for

    @property
    def warm_start_available(self):
        return self.solver == "highspy" and highspy is not None

    def var(self, key, lo=0.0, hi=1.0, integer=True, cost=0.0):
        self.idx[key] = len(self.lo)
        self.lo.append(lo); self.hi.append(hi); self.integ.append(int(integer)); self.cost.append(cost)
 
    def con(self, terms, lo, hi, name=""):
        """
        terms: iterable of (key, coef) or None (skipped).  lo <= sum <= hi.
        """
        i = len(self.lb)
        for t in terms:
            if t is None:
                continue

            key, coef = t
            self.r.append(i); self.c.append(self.idx[key]); self.v.append(coef)

        self.lb.append(lo); self.ub.append(hi); self.names.append(name)
 
    def solve(self, time_limit, gap, disp, x0=None, abs_gap=None):
        """
        x0: optional starting schedule (warm start). Used only with highspy; scipy's milp has
        no way to pass a starting solution, so there it is ignored.
        abs_gap: optional absolute MIP gap in objective points (highspy only; scipy's milp has
        no such option, so there only the relative gap applies).
        """
        self.solver_calls += 1
        solve_started = time.perf_counter()

        try:
            if self.warm_start_available:
                try:
                    return self._solve_highspy(time_limit, gap, disp, x0, abs_gap=abs_gap)
                except Exception as exc:  # unexpected highspy API/version problem
                    print(f"highspy solve failed ({exc!r}); using scipy.optimize.milp from now on")
                    self.solver = "scipy"
            return self._solve_scipy(time_limit, gap, disp)
        finally:
            self.solve_seconds += time.perf_counter() - solve_started

    def _solve_highspy(self, time_limit, gap, disp, x0, kill_after=None, abs_gap=None):
        n, m = len(self.lo), len(self.lb)
        A = csc_array((self.v, (self.r, self.c)), shape=(m, n), dtype=float)
        A.sum_duplicates()
        args = dict(
            n=n, m=m,
            cost=np.asarray(self.cost, dtype=float),
            lo=np.asarray(self.lo, dtype=float), hi=np.asarray(self.hi, dtype=float),
            lb=np.asarray(self.lb, dtype=float), ub=np.asarray(self.ub, dtype=float),
            a_start=A.indptr.astype(np.int32), a_index=A.indices.astype(np.int32),
            a_value=A.data.astype(float), integ=np.asarray(self.integ, dtype=bool),
            time_limit=float(time_limit), gap=float(gap), disp=bool(disp),
        )

        if not self.watchdog:
            return OptimizeResult(**run_highs(**args, x0=x0, abs_gap=abs_gap))

        # Watchdog: run the solve as its own process (highs_worker.py) and stop it if it runs
        # well past its time limit (HiGHS can very rarely get stuck where the limit isn't checked).
        if kill_after is None:
            kill_after = time_limit + max(15.0, 0.5 * time_limit)
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
            np.savez(inp, **args, has_x0=x0 is not None,
                     abs_gap=float(abs_gap) if abs_gap is not None else -1.0,
                     x0=np.asarray(x0, dtype=float) if x0 is not None else np.empty(0))
            try:
                subprocess.run([sys.executable, str(WORKER), str(inp), str(out)],
                               timeout=kill_after, check=True)
            except subprocess.TimeoutExpired:
                print(f"Watchdog: a solve with a {time_limit:.0f}s limit was still running after "
                      f"{kill_after:.0f}s and was stopped; treating it as no new schedule.")
                return OptimizeResult(
                    x=None, fun=np.nan, status=1, success=False,
                    message=f"Stopped by watchdog after {kill_after:.0f}s "
                            f"(solver ignored its {time_limit:.0f}s time limit)",
                    mip_gap=np.nan, mip_dual_bound=np.nan,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"highs_worker.py exited with code {exc.returncode}") from exc

            d = np.load(out)
            return OptimizeResult(
                x=d["x"].copy() if bool(d["has_x"]) else None,
                fun=float(d["fun"]), status=int(d["status"]), success=bool(d["success"]),
                message=str(d["message"]), mip_gap=float(d["mip_gap"]),
                mip_dual_bound=float(d["mip_dual_bound"]),
            )

    def _solve_scipy(self, time_limit, gap, disp):
        n = len(self.lo)

        A = csr_array(
            (self.v, (self.r, self.c)),
            shape=(len(self.lb), n),
            dtype=float,
        )

        return milp(
            c=np.asarray(self.cost, dtype=float),
            constraints=LinearConstraint(
                A,
                np.asarray(self.lb, dtype=float),
                np.asarray(self.ub, dtype=float),
            ),
            integrality=np.asarray(self.integ, dtype=np.uint8),
            bounds=Bounds(
                np.asarray(self.lo, dtype=float),
                np.asarray(self.hi, dtype=float),
            ),
            options={
                "time_limit": float(time_limit),
                "mip_rel_gap": float(gap),
                "disp": bool(disp),
                "presolve": True,
            },
        )

def scaled(lst, k):
    return [(key, coef * k) for key, coef in (t for t in lst if t is not None)]

def next_day(d, days, cfg):
    """
    The day whose shifts must start at least min_rest_hours after day d's shifts end, and the
    hours to add to that day's clock times: (day, offset) or None. With cfg.cyclic_week the
    week repeats, so Sunday's shifts are checked against the following Monday (+168 h).
    """
    days = sorted(days)
    if d + 1 in days:
        return d + 1, 0.0
    if cfg.cyclic_week and len(days) > 1 and d == days[-1]:
        return days[0], 24.0 * (days[-1] + 1 - days[0])
    return None

def rest_tail_blocks(cfg):
    """
    Most full blocks a barista may work after a rest block before the next break or the end of
    the shift. The rest is taken at the start of its block, so the remaining
    (BLOCK - rest_minutes) of that block already count toward the 3-hour limit.
    10-minute rests: (180 - 20) // 30 = 5 blocks.
    """
    return (180 - (BLOCK - cfg.rest_minutes)) // BLOCK

def build_model(staff: pd.DataFrame, avail: pd.DataFrame, demand: pd.DataFrame, cfg: Config,
                use_u: bool = True) -> Builder:
    """
    Full model: shifts, rest and meal breaks, coverage. Used for stage 1 (use_u=False: no
    break-position term) and stage 2 / single-stage (use_u=True).

    Rest breaks last cfg.rest_minutes and are taken at the start of their 30-min block, so each
    block is covered in two parts: the rest window (resting baristas are off the floor) and the
    rest of the block (they are back). Meal breaks take the whole block.
    """
    B       = list(staff.barista_id)
    skill   = dict(zip(staff.barista_id, staff.skill))
    Rt      = dict(zip(staff.barista_id, staff.req_target))
    Lo      = dict(zip(staff.barista_id, staff.req_min))
    Hi      = dict(zip(staff.barista_id, staff.req_max))
    A, PR   = availability_dict(avail), preferred_dict(avail)

    n = avail.groupby("day").h.max().to_dict()  # blocks per day
    D = sorted(n)
    H = {d: range(1, n[d] + 1) for d in D}
    t_start = {(d, h): 24 * d + m / 60 for d, h, m in avail[["day", "h", "start_min"]]
               .drop_duplicates().itertuples(index=False)}      # hours since Monday 12am
    Mu = 2 * max(n.values()) + 4                                # big-M for break-position terms
    rho = cfg.rest_minutes / BLOCK                              # share of a block in the rest window
    K_after = rest_tail_blocks(cfg)                             # full blocks allowed after a rest

    M = Builder(cfg.solver, cfg.solve_watchdog)
    for s in ("sN", "sS", "sE", "sT"):
        M.slack_hours[s] = (BLOCK - cfg.rest_minutes) / 60
        M.slack_hours[s + "r"] = cfg.rest_minutes / 60

    def T(name, b, d, h, coef=1.0):
        """
        term for variable (name,b,d,h); None if outside the day or barista unavailable
        """
        if 1 <= h <= n[d] and A[b, d, h]:
            return (name, b, d, h), coef
        return None
 
    # variables
    for b in B:
        for d in D:
            active = any(A[b, d, h] for h in H[d])

            for h in H[d]:
                a = float(A[b, d, h])
                M.var(("x", b, d, h), hi=a, cost=0.5 - cfg.w_preferred * PR[b, d, h]) # 0.5 paid h per block
                M.var(("y", b, d, h), hi=a, cost=cfg.w_shift)
                M.var(("e", b, d, h), hi=a)
                M.var(("r", b, d, h), hi=a)
                M.var(("m", b, d, h), hi=a, cost=-0.5)          # meal block is unpaid
                M.var(("r1", b, d, h), hi=a if use_u else 0.0)  # first rest break
                M.var(("r2", b, d, h), hi=a if use_u else 0.0)  # second rest break
            
            f = 1.0 if active else 0.0
            M.var(("o", b, d), hi=f)
            M.var(("t", b, d), hi=f)
            M.var(("q", b, d), hi=f)
            for un in ("u1", "u2", "um"):   # rest break 1, rest break 2, meal break
                M.var((un, b, d), hi=INF if (active and use_u) else 0.0, integer=False,
                    cost=cfg.w_break if use_u else 0.0)
        
        M.var(("v", b), hi=INF, integer=False, cost=cfg.w_hours_short)       # hours shortfall
        M.var(("dev", b), hi=INF, integer=False, cost=cfg.w_hours_dev)            # |paid - requested|

    # slack variables: "s?" covers the part of the block after the rest window, "s?r" the rest
    # window itself; costs are weighted by how much of the block each part lasts
    for d in D:
        for h in H[d]:
            for s, w in (("sN", cfg.w_headcount), ("sS", cfg.w_skill), ("sE", cfg.w_experienced),
                         ("sT", cfg.w_trainee)):
                M.var((s, d, h), hi=INF, integer=False, cost=w * (1 - rho))
                M.var((s + "r", d, h), hi=INF, integer=False, cost=w * rho)

    # per barista / day constraints
    for b in B:
        for d in D:
            if not any(A[b, d, h] for h in H[d]):
                continue    # everything is fixed at 0

            nm = f"{b}|d{d}"
            X = lambda h, c=1.0: T("x", b, d, h, c)
            Y = lambda h, c=1.0: T("y", b, d, h, c)
            E = lambda h, c=1.0: T("e", b, d, h, c)
            R = lambda h, c=1.0: T("r", b, d, h, c)
            Ml = lambda h, c=1.0: T("m", b, d, h, c)
            o, t, q = ("o", b, d), ("t", b, d), ("q", b, d)
            Lterms = [X(h) for h in H[d]]   # L_bd = sum x

            # shift structure: x_h - x_{h-1} = y_h - e_{h-1}
            for h in range(1, n[d] + 2):
                M.con([X(h), X(h - 1, -1), Y(h, -1), E(h - 1)], 0, 0, f"link|{nm}|{h}")

            for h in H[d]:
                if A[b, d, h]:
                    # flags stay within working hours
                    M.con([Y(h), X(h, -1)], -INF, 0, f"y<=x|{nm}|{h}")
                    M.con([E(h), X(h, -1)], -INF, 0, f"e<=x|{nm}|{h}")

                    # breaks: inside the shift, never first/last block, never adjacent
                    M.con([R(h), Ml(h), X(h, -1)], -INF, 0, f"brk<=x|{nm}|{h}")
                    M.con([R(h), Ml(h), X(h - 1, -1)], -INF, 0, f"brk_edgeL|{nm}|{h}")
                    M.con([R(h), Ml(h), X(h + 1, -1)], -INF, 0, f"brk_edgeR|{nm}|{h}")
                    M.con([R(h), Ml(h), R(h + 1), Ml(h + 1)], -INF, 1, f"brk_adj|{nm}|{h}")
                    # (r_h + m_h <= 1 is implied by the edge constraints, so it is not added separately)

            # one shift per day
            M.con([Y(h) for h in H[d]], -INF, 1, f"oneshift|{nm}")

            # shift lengths
            M.con(Lterms + scaled([Y(h) for h in H[d]], -cfg.min_shift_blocks), 0, INF, f"Lmin|{nm}")
            M.con(Lterms + scaled([Y(h) for h in H[d]], -cfg.max_shift_blocks), -INF, 0, f"Lmax|{nm}")

            # WA: no more than 3 consecutive hours of work without a rest break. A duty-free meal
            # is not work, so it also ends a stretch of work.
            # (a) any 7 consecutive blocks contain a rest or meal block (at most 6 blocks = 3 h)
            for h in range(1, n[d] - 5):
                M.con([X(k) for k in range(h, h + 7)] + [R(k, -1) for k in range(h, h + 7)]
                      + [Ml(k, -1) for k in range(h, h + 7)],
                      -INF, 6, f"3h|{nm}|{h}")
            # (b) after a rest block, at most K_after more full blocks before the next break or
            # the end of the shift (the rest of the rest block is already work time)
            for h in H[d]:
                if A[b, d, h]:
                    M.con([R(h)]
                          + [R(k, -1) for k in range(h + 1, h + K_after + 2)]
                          + [Ml(k, -1) for k in range(h + 1, h + K_after + 2)]
                          + [E(k, -1) for k in range(h, h + K_after + 1)],
                          -INF, 0, f"3h_after_rest|{nm}|{h}")

            # rest-break count
            M.con([R(h) for h in H[d]] + [(o, -1), (t, -2)], 0, 0, f"nrest|{nm}") # sum r = o + 2t
            M.con([(o, 1), (t, 1)], -INF, 1, f"o+t|{nm}") # o + t <= 1
            
            M.con(Lterms + [(o, -7), (t, -14)], 0, INF, f"brkLmin|{nm}") # 7o+14t <= L
            M.con(Lterms + [(o, -7), (t, -10)], -INF, 6, f"brkLmax|{nm}") # L <= 6+7o+10t
 
            # meal break: needed iff L > 10 blocks
            M.con(Lterms + [(q, -(cfg.max_shift_blocks - 10))], -INF, 10, f"meal_req|{nm}")
            M.con(Lterms + [(q, -11)], 0, INF, f"meal_only_if_long|{nm}")
            M.con([Ml(h) for h in H[d]] + [(q, -1)], 0, 0, f"nmeal|{nm}") # at most 1
            
            # falls within 2-5 hours
            for h in H[d]:
                if A[b, d, h]:
                    M.con([Ml(h)] + [Y(k, -1) for k in range(max(1, h - 10), h - 3)],
                          -INF, 0, f"meal_window|{nm}|{h}")
                    # WA: no more than 5 consecutive hours without a meal, so at most 10 blocks
                    # after the meal: a meal in block h means the shift ends by block h + 10
                    M.con([Ml(h)] + [E(k) for k in range(h + 11, n[d] + 1)],
                          -INF, 1, f"meal_after5h|{nm}|{h}")

            ypos = [Y(h, float(h)) for h in H[d]]
            epos = [E(h, float(h)) for h in H[d]]
            if use_u:
                for h in H[d]:  # r = r1 + r2
                    if A[b, d, h]:
                        M.con([R(h), T("r1", b, d, h, -1), T("r2", b, d, h, -1)], 0, 0, f"rsplit|{nm}|{h}")
                M.con([T("r1", b, d, h) for h in H[d]] + [(o, -1), (t, -1)], 0, 0, f"r1cnt|{nm}")
                M.con([T("r2", b, d, h) for h in H[d]] + [(t, -1)], 0, 0, f"r2cnt|{nm}")
                P1 = [T("r1", b, d, h, float(h)) for h in H[d]]
                P2 = [T("r2", b, d, h, float(h)) for h in H[d]]
                Pm = [Ml(h, float(h)) for h in H[d]]

                def dist(ukey, pos, flag, wa, wz):
                    """
                    ukey >= |pos - (wa*a + wz*z)| when flag = 1
                    """
                    for sgn in (1, -1):
                        M.con([(ukey, 1), (flag, -Mu)] + scaled(pos, -sgn)
                            + scaled(ypos, sgn * wa) + scaled(epos, sgn * wz), -Mu, INF, f"{ukey[0]}|{nm}")

                dist(("u1", b, d), P1, o, 0.5, 0.5)      # one rest break: middle
                dist(("u1", b, d), P1, t, 0.75, 0.25)    # two rest breaks: first at 1/4
                dist(("u2", b, d), P2, t, 0.25, 0.75)    # second at 3/4
                dist(("um", b, d), Pm, q, 0.5, 0.5)      # meal break: middle

            # minimum rest before the next day's shift (Sunday -> next Monday if cyclic_week)
            nxt = next_day(d, D, cfg)
            if nxt is not None:
                d2, offset = nxt
                for h in H[d]:
                    if A[b, d, h]:
                        end = t_start[d, h] + 0.5
                        ks = [k for k in H[d2] if t_start[d2, k] + offset - end < cfg.min_rest_hours]
                        M.con([E(h)] + [T("y", b, d2, k) for k in ks], -INF, 1, f"rest|{nm}|{h}")

    # weekly constraints
    all_paid = []
    for b in B:
        # paid hours
        P = [T("x", b, d, h, 0.5) for d in D for h in H[d]] + [T("m", b, d, h, -0.5) for d in D for h in H[d]]
        all_paid += P

        M.con([T("y", b, d, h) for d in D for h in H[d]],
              -INF, cfg.max_work_days, f"maxdays|{b}")                      # max workdays
        M.con(P, -INF, min(Hi[b], cfg.max_weekly_hours), f"hours_cap|{b}")  # max paid hours
        M.con(P + [(("v", b), 1)], Lo[b], INF, f"hours_floor_soft|{b}") # min req hours

        M.con(P + [(("dev", b), -1)],
              -INF, Rt[b], f"dev+|{b}")             # dev >= P - R
        M.con(scaled(P, -1) + [(("dev", b), -1)],
              -INF, -Rt[b], f"dev-|{b}")            # dev >= R - P

    if cfg.max_total_paid_hours is not None:       # optional weekly labor budget
        M.con(all_paid, -INF, cfg.max_total_paid_hours, "total_paid_hours_cap")

    # coverage per block, in two parts:
    #   rest window (first rest_minutes): baristas on a rest or meal break are off the floor
    #   rest of the block:                only baristas on a meal break are off the floor
    dem = demand.set_index(["day", "h"])
    for d in D:
        for h in H[d]:
            full = lambda b, c=1.0: [T("x", b, d, h, c), T("m", b, d, h, -c)]
            rest = lambda b, c=1.0: full(b, c) + [T("r", b, d, h, -c)]
            r_ = dem.loc[(d, h)]
            nm = f"d{d}|h{h}"

            for part, f in (("", full), ("r", rest)):
                allf = [t for b in B for t in f(b)]
                skf = [t for b in B for t in f(b, float(skill[b]))]
                exp_ = [t for b in B if skill[b] > cfg.senior_above for t in f(b)]
                men_ = [t for b in B if skill[b] > cfg.mentor_above for t in f(b)]
                tr = [t for b in B if skill[b] == 1 for t in f(b)]
                tag = f"{nm}|{part or 'main'}"

                M.con(allf + [(("sN" + part, d, h), 1)], r_.n_min, INF, f"Nmin|{tag}")  # min headcount
                M.con(skf + [(("sS" + part, d, h), 1)], r_.s_min, INF, f"Smin|{tag}")   # min skill
                M.con(exp_ + [(("sE" + part, d, h), 1)], 1, INF, f"Exp|{tag}")         # >= 1 experienced
                # at most kappa trainees per non-trainee, both counted on the floor. Soft: the
                # shifts can come from a stage that counts a mentor present for the whole shift,
                # so a break may leave a trainee without one; that shows up as sT, not infeasibility.
                M.con(tr + scaled(men_, -cfg.kappa) + [(("sT" + part, d, h), -1)],
                      -INF, 0, f"ratio|{tag}")
                if part == "":   # caps: the most people are on the floor outside the rest window
                    M.con(allf, -INF, r_.n_max, f"Nmax|{nm}")
                    M.con(skf, -INF, r_.s_max, f"Smax|{nm}")

    return M

def build_shift_model(staff: pd.DataFrame, avail: pd.DataFrame, demand: pd.DataFrame, cfg: Config,
                use_u: bool = True) -> Builder:
    """
    Shift-only model (break_aware_stage1=False): q accounts for unpaid meals; no break
    placement or feasibility, so everyone scheduled counts as on the floor.
    """
    B       = list(staff.barista_id)
    skill   = dict(zip(staff.barista_id, staff.skill))
    Rt      = dict(zip(staff.barista_id, staff.req_target))
    Lo      = dict(zip(staff.barista_id, staff.req_min))
    Hi      = dict(zip(staff.barista_id, staff.req_max))
    A, PR   = availability_dict(avail), preferred_dict(avail)

    n = avail.groupby("day").h.max().to_dict()  # blocks per day
    D = sorted(n)
    H = {d: range(1, n[d] + 1) for d in D}
    t_start = {(d, h): 24 * d + m / 60 for d, h, m in avail[["day", "h", "start_min"]]
               .drop_duplicates().itertuples(index=False)}      # hours since Monday 12am
    Mu = 2 * max(n.values()) + 4                                # big-M for break-position terms

    M = Builder(cfg.solver, cfg.solve_watchdog)
    M.slack_hours = {"sN": BLOCK / 60, "sS": BLOCK / 60, "sE": BLOCK / 60}

    def T(name, b, d, h, coef=1.0):
        """
        term for variable (name,b,d,h); None if outside the day or barista unavailable
        """
        if 1 <= h <= n[d] and A[b, d, h]:
            return (name, b, d, h), coef
        return None
 
    # variables
    for b in B:
        for d in D:
            active = any(A[b, d, h] for h in H[d])

            for h in H[d]:
                a = float(A[b, d, h])
                M.var(("x", b, d, h), hi=a, cost=0.5 - cfg.w_preferred * PR[b, d, h]) # 0.5 paid h per block
                M.var(("y", b, d, h), hi=a, cost=cfg.w_shift)
                M.var(("e", b, d, h), hi=a)
            f = 1.0 if active else 0.0
            M.var(("q", b, d), hi=f, cost=-0.5)
        
        M.var(("v", b), hi=INF, integer=False, cost=cfg.w_hours_short)       # hours shortfall
        M.var(("dev", b), hi=INF, integer=False, cost=cfg.w_hours_dev)            # |paid - requested|

    # slack variables
    for d in D:
        for h in H[d]:
            for s, w in (("sN", cfg.w_headcount), ("sS", cfg.w_skill), ("sE", cfg.w_experienced)):
                M.var((s, d, h), hi=INF, integer=False, cost=w)
 
    # per barista / day constraints
    for b in B:
        for d in D:
            if not any(A[b, d, h] for h in H[d]):
                continue    # everything is fixed at 0

            nm = f"{b}|d{d}"
            X = lambda h, c=1.0: T("x", b, d, h, c)
            Y = lambda h, c=1.0: T("y", b, d, h, c)
            E = lambda h, c=1.0: T("e", b, d, h, c)
            R = lambda h, c=1.0: T("r", b, d, h, c)
            Ml = lambda h, c=1.0: T("m", b, d, h, c)
            o, t, q = ("o", b, d), ("t", b, d), ("q", b, d)
            Lterms = [X(h) for h in H[d]]   # L_bd = sum x
 
            # shift structure: x_h - x_{h-1} = y_h - e_{h-1}
            for h in range(1, n[d] + 2):
                M.con([X(h), X(h - 1, -1), Y(h, -1), E(h - 1)], 0, 0, f"link|{nm}|{h}")
            
            for h in H[d]:
                if A[b, d, h]:
                    # flags stay within working hours
                    M.con([Y(h), X(h, -1)], -INF, 0, f"y<=x|{nm}|{h}")
                    M.con([E(h), X(h, -1)], -INF, 0, f"e<=x|{nm}|{h}")

            # one shift per day
            M.con([Y(h) for h in H[d]], -INF, 1, f"oneshift|{nm}")

            # shift lengths
            M.con(Lterms + scaled([Y(h) for h in H[d]], -cfg.min_shift_blocks), 0, INF, f"Lmin|{nm}")
            M.con(Lterms + scaled([Y(h) for h in H[d]], -cfg.max_shift_blocks), -INF, 0, f"Lmax|{nm}")
 
            # Meal duration only: no placement or break-feasibility constraints.
            M.con(Lterms + [(q, -(cfg.max_shift_blocks - 10))],
                  -INF, 10, f"meal_req|{nm}")
            M.con(Lterms + [(q, -11)], 0, INF, f"meal_only_if_long|{nm}")

            # minimum rest before the next day's shift (Sunday -> next Monday if cyclic_week)
            nxt = next_day(d, D, cfg)
            if nxt is not None:
                d2, offset = nxt
                for h in H[d]:
                    if A[b, d, h]:
                        end = t_start[d, h] + 0.5
                        ks = [k for k in H[d2] if t_start[d2, k] + offset - end < cfg.min_rest_hours]
                        M.con([E(h)] + [T("y", b, d2, k) for k in ks], -INF, 1, f"rest|{nm}|{h}")

    # weekly constraints
    all_paid = []
    for b in B:
        # paid hours
        P = [T("x", b, d, h, 0.5) for d in D for h in H[d]] + [(("q", b, d), -0.5) for d in D]
        all_paid += P

        M.con([T("y", b, d, h) for d in D for h in H[d]],
              -INF, cfg.max_work_days, f"maxdays|{b}")                      # max workdays
        M.con(P, -INF, min(Hi[b], cfg.max_weekly_hours), f"hours_cap|{b}")  # max paid hours
        M.con(P + [(("v", b), 1)], Lo[b], INF, f"hours_floor_soft|{b}") # min req hours

        M.con(P + [(("dev", b), -1)],
              -INF, Rt[b], f"dev+|{b}")             # dev >= P - R
        M.con(scaled(P, -1) + [(("dev", b), -1)],
              -INF, -Rt[b], f"dev-|{b}")            # dev >= R - P

    if cfg.max_total_paid_hours is not None:       # optional weekly labor budget
        M.con(all_paid, -INF, cfg.max_total_paid_hours, "total_paid_hours_cap")

    # coverage per block
    dem = demand.set_index(["day", "h"])
    for d in D:
        for h in H[d]:
            f = lambda b, c=1.0: [T("x", b, d, h, c)]

            allf = [t for b in B for t in f(b)]
            skf = [t for b in B for t in f(b, float(skill[b]))]
            exp_ = [t for b in B if skill[b] > cfg.senior_above for t in f(b)]
            men_ = [t for b in B if skill[b] > cfg.mentor_above for t in f(b)]
            tr = [t for b in B if skill[b] == 1 for t in f(b)]
            r_ = dem.loc[(d, h)]

            nm = f"d{d}|h{h}"
            M.con(allf + [(("sN", d, h), 1)], r_.n_min, INF, f"Nmin|{nm}")  # min required coverage
            M.con(allf, -INF, r_.n_max, f"Nmax|{nm}")                       # max allowed coverage

            M.con(skf + [(("sS", d, h), 1)], r_.s_min, INF, f"Smin|{nm}")   # min skill
            M.con(skf, -INF, r_.s_max, f"Smax|{nm}")                        # max skill

            M.con(exp_ + [(("sE", d, h), 1)], 1, INF, f"Exp|{nm}")          # at least one exp staff
            M.con(tr + scaled(men_, -cfg.kappa), -INF, 0, f"ratio|{nm}")        # at most kappa tr per men_

    return M

def solve_shift_days(M, avail, cfg):
    """
    Rolling-window neighborhood search over days; keeps the best full schedule.

    1. Seed: the whole week with the real objective for cfg.seed_time seconds (falls back to a
       zero-objective solve if no schedule is found in time).
    2. Passes: pass k frees every window of k consecutive days (wrapping around the week) while
       the other days stay fixed. Each window gets per_solve_per_day seconds per free day
       (pass 1: at least first_pass_min, since it fills each day from the near-empty seed).
       With highspy, every solve starts from the best schedule so far (warm start).
    3. Polish (warm starts only): the whole week from the best schedule for cfg.polish_time.
    """
    passes = cfg.passes
    days = sorted(int(d) for d in avail.day.unique())
    costs = np.asarray(M.cost, dtype=float).copy()
    original_lo, original_hi = M.lo.copy(), M.hi.copy()
    budget = float(cfg.time_limit)
    if budget <= 0:
        raise ValueError("time_limit must be positive")
    deadline = time.monotonic() + budget
    warm = M.warm_start_available
    # shift and break decisions that are held fixed outside the free window
    fixable = {"x", "y", "e", "r", "m", "o", "t", "q"}
    seed = None

    def fix_outside(free_days, best):
        M.lo, M.hi = original_lo.copy(), original_hi.copy()
        if free_days is None:
            return
        for key, i in M.idx.items():
            if key[0] in fixable and len(key) >= 3 and key[2] not in free_days:
                value = float(round(best[i]))
                M.lo[i] = M.hi[i] = value

    try:
        # 1. Seed: the whole week with the real objective
        print(f"Stage 1 seed: whole week, up to {min(cfg.seed_time, budget):.0f}s"
              f"{' (highspy, warm starts on)' if warm else ' (scipy milp, no warm starts)'}")
        seed = M.solve(min(cfg.seed_time, budget), cfg.gap, disp=not cfg.quiet)
        if seed.x is None:
            print("Seed found no schedule in time; retrying with a zero objective.")
            M.cost = np.zeros(len(costs)).tolist()
            seed = M.solve(min(10.0, max(deadline - time.monotonic(), 1.0)), cfg.gap, disp=False)
            M.cost = costs.tolist()
            if seed.x is None:
                return seed
        best = seed.x.copy()
        best_obj = float(costs @ best)
        print(f"Stage 1 seed: best weekly objective {best_obj:.2f}")

        # 2. Neighborhood passes
        for sweep in range(passes):
            M.passes_started += 1
            solves_this_pass = 0
            before = best_obj
            # sweep starts at 0, so window sizes are 1, 2, 3, ...
            window_size = min(sweep + 1, len(days))
            per_solve = min(
                cfg.per_solve_max,
                max(cfg.per_solve_min, cfg.per_solve_per_day * window_size),
            )
            if sweep == 0:
                # Pass 1 fills each day from the near-empty seed, which needs a few seconds per
                # day; cut short, a solve returns the schedule unchanged and the day stays empty.
                # These solves usually reach optimal and stop well before the limit.
                per_solve = max(per_solve, cfg.first_pass_min)
            order = days[sweep % len(days):] + days[:sweep % len(days)]
            windows = []
            for day in order:
                position = days.index(day)
                free_days = frozenset(
                    days[(position + offset) % len(days)]
                    for offset in range(window_size)
                )
                if free_days not in windows:   # a full-week window only needs one solve
                    windows.append(free_days)

            for free_days in windows:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                fix_outside(free_days, best)
                result = M.solve(min(per_solve, remaining), cfg.gap * 2,
                                 disp=not cfg.quiet, x0=best if warm else None)
                solves_this_pass += 1
                if result.x is not None:
                    candidate_obj = float(costs @ result.x)
                    if candidate_obj < best_obj - 1e-6:
                        best, best_obj = result.x.copy(), candidate_obj
                print(
                    f"Stage 1 pass {sweep + 1}, "
                    f"free days {[DAYS[d] for d in sorted(free_days)]}: "
                    f"best weekly objective {best_obj:.2f}"
                )

            if solves_this_pass == len(windows):
                M.passes_completed += 1
            improvement = before - best_obj
            relative_improvement = improvement / max(abs(before), 1.0)

            print(
                f"Pass {sweep + 1}: improvement {improvement:.2f} "
                f"({relative_improvement:.2%})"
            )

            if time.monotonic() >= deadline:
                break

            # Stop early for small improvements, but never before cfg.min_passes passes.
            if sweep + 1 >= cfg.min_passes and relative_improvement < 0.001:
                print("Stopping: improvement over the last pass was below 0.1%.")
                break

        # 3. Polish: the whole week, starting from the best schedule (needs warm starts)
        remaining = deadline - time.monotonic()
        if warm and cfg.polish_time > 0 and remaining > 1.0:
            fix_outside(None, best)
            result = M.solve(min(cfg.polish_time, remaining), cfg.gap,
                             disp=not cfg.quiet, x0=best)
            if result.x is not None:
                candidate_obj = float(costs @ result.x)
                if candidate_obj < best_obj - 1e-6:
                    best, best_obj = result.x.copy(), candidate_obj
            print(f"Stage 1 polish (whole week): best weekly objective {best_obj:.2f}")

        return OptimizeResult(
            x=best, fun=best_obj, status=1, success=False,
            message="Daily-neighborhood heuristic; no global optimality certificate",
            mip_gap=np.nan, mip_dual_bound=np.nan,
        )
    finally:
        M.cost = costs.tolist()
        M.lo, M.hi = original_lo, original_hi

# -----
# Stage 3: break-aware repair
# -----
# Integer decisions held at the incumbent outside the free window. The break-position terms
# u1/u2/um are continuous and only score where the (fixed) breaks sit, so they stay free
# everywhere; outside the window they settle at the incumbent's values anyway.
STAGE3_FIXABLE = ("x", "y", "e", "r", "m", "r1", "r2", "o", "t", "q")


def floor_counts(M: Builder, x, avail):
    """Baristas on the floor outside the rest window per (day, block): sum of x - m."""
    floor = {(int(d), int(h)): 0.0 for d, h in avail[["day", "h"]].drop_duplicates()
             .itertuples(index=False)}
    for key, i in M.idx.items():
        if key[0] == "x":
            floor[key[2], key[3]] += x[i]
        elif key[0] == "m":
            floor[key[2], key[3]] -= x[i]
    return {k: round(v) for k, v in floor.items()}


def shortage_by_day(M: Builder, x, tol=1e-6):
    """Objective points of coverage shortage (all slack variables x cost) per day."""
    pen = {}
    for key, i in M.idx.items():
        if key[0] in SLACK_NAMES and x[i] > tol:
            pen[key[1]] = pen.get(key[1], 0.0) + x[i] * M.cost[i]
    return pen


def schedule_metrics(M: Builder, x, tol=1e-6):
    """Objective and shortage totals of a full-model solution vector (for before/after)."""
    hours = {"sN": 0.0, "sS": 0.0, "sE": 0.0, "sT": 0.0}
    v = dev = paid = 0.0
    for key, i in M.idx.items():
        k = key[0]
        if k in SLACK_NAMES and x[i] > tol:
            hours[k.rstrip("r")] += x[i] * M.slack_hours[k]
        elif k == "v":
            v += max(0.0, x[i])
        elif k == "dev":
            dev += max(0.0, x[i])
        elif k == "x":
            paid += 0.5 * x[i]
        elif k == "m":
            paid -= 0.5 * x[i]
    return {
        "objective": float(np.dot(np.asarray(M.cost, dtype=float), x)),
        "headcount_shortage_person_hours": hours["sN"],
        "skill_shortage_point_hours": hours["sS"],
        "experienced_shortage_person_hours": hours["sE"],
        "trainee_without_mentor_person_hours": hours["sT"],
        "minimum_hours_shortfall_total": v,
        "target_hours_deviation_total": dev,
        "total_paid_hours": round(paid, 2),
    }


def cap_diagnostic(M: Builder, x, avail, demand, tol=1e-6):
    """
    Headcount-short blocks whose floor count (outside the rest window) already equals the cap
    n_max: no extra person can be added there to cover the breaks, whatever the search does.
    Returns (short blocks, short blocks at the cap, list of the at-cap blocks).
    """
    floor = floor_counts(M, x, avail)
    nmax = {(int(d), int(h)): int(n) for d, h, n in demand[["day", "h", "n_max"]]
            .itertuples(index=False)}
    short = sorted({(key[1], key[2]) for key, i in M.idx.items()
                    if key[0] in ("sN", "sNr") and x[i] > tol})
    at_cap = [b for b in short if floor[b] >= nmax[b]]
    return len(short), len(at_cap), at_cap


def block_shortage(M: Builder, x, tol=1e-6):
    """Objective points of coverage shortage per (day, block)."""
    pen = {}
    for key, i in M.idx.items():
        if key[0] in SLACK_NAMES and x[i] > tol:
            pen[key[1], key[2]] = pen.get((key[1], key[2]), 0.0) + x[i] * M.cost[i]
    return pen


def stage3_windows(M: Builder, x, avail, demand, days, n_donors, group_size=3):
    """
    Candidate windows, best first. A window is ("day", days) or ("barista", baristas).
      1. Alternating: every day with a coverage shortage alone (worst first), and barista
         windows. Each barista is scored by the shortage in the blocks where they are available;
         ranked baristas are grouped group_size at a time (best first). A barista window frees
         those baristas' whole week, so their hours can move between days, which a single-day
         window cannot do.
      2. Each short day (worst first) with each of the n_donors days with the most spare
         coverage (person-hours on the floor above the minimum headcount), then with the day
         before and the day after.
    Returns (windows, shortage per day, shortage targeted per window).
    """
    pen = shortage_by_day(M, x)
    blocks = block_shortage(M, x)
    floor = floor_counts(M, x, avail)
    nmin = {(int(d), int(h)): float(n) for d, h, n in demand[["day", "h", "n_min"]]
            .itertuples(index=False)}
    spare = {d: 0.0 for d in days}
    for (d, h), f in floor.items():
        spare[d] += 0.5 * max(0.0, f - nmin[d, h])

    short_days = sorted((d for d in pen if pen[d] > 1e-6), key=lambda d: -pen[d])
    singles = [("day", frozenset({d})) for d in short_days]
    target = {w: pen[next(iter(w[1]))] for w in singles}
    groups = []

    if group_size > 0 and blocks:
        av = avail[avail.available == 1]
        score = {}
        for b, d, h in av[["barista_id", "day", "h"]].itertuples(index=False):
            p = blocks.get((int(d), int(h)), 0.0)
            if p:
                score[b] = score.get(b, 0.0) + p
        ranked = sorted((b for b in score if score[b] > 1e-6), key=lambda b: -score[b])
        for k in range(0, len(ranked), group_size):
            group = ranked[k:k + group_size]
            w = ("barista", frozenset(group))
            groups.append(w)
            target[w] = sum(score[b] for b in group)

    # alternate single days and barista groups so both kinds get search time
    out = []
    for k in range(max(len(singles), len(groups))):
        out += singles[k:k + 1] + groups[k:k + 1]

    for d in short_days:
        donors = sorted((k for k in days if k != d), key=lambda k: (-spare[k], pen.get(k, 0.0)))
        i = days.index(d)
        cands = [frozenset({d, k}) for k in donors[:n_donors]]
        cands += [frozenset({d, days[(i - 1) % len(days)]}), frozenset({d, days[(i + 1) % len(days)]})]
        for c in cands:
            w = ("day", c)
            if w not in target:
                out.append(w)
                target[w] = sum(pen.get(k, 0.0) for k in c)
    return out, pen, target


def exact_slacks(M: Builder, x, cfg: Config):
    """
    Re-solve once with every integer decision (shifts, breaks) fixed to x, so the continuous
    variables (coverage slacks, hour shortfalls, break-position terms) take their exact smallest
    values. A time-limited MIP solve can stop with a slack a little larger than the real gap; the
    schedule itself is unchanged, and the objective can only go down. Returns x (improved or not).
    """
    lo0, hi0 = list(M.lo), list(M.hi)
    lo, hi = lo0.copy(), hi0.copy()
    for i, integ in enumerate(M.integ):
        if integ:
            lo[i] = hi[i] = float(round(x[i]))
    try:
        M.lo, M.hi = lo, hi
        res = M.solve(30.0, 0.0, disp=False)
    finally:
        M.lo, M.hi = lo0, hi0
    costs = np.asarray(M.cost, dtype=float)
    if res.x is not None and float(costs @ res.x) <= float(costs @ x) + 1e-6:
        return res.x.copy()
    return np.asarray(x, dtype=float)


def repair_breaks(staff, avail, demand, cfg: Config, x_start):
    """
    Stage 3. Re-solve the full model (shifts and breaks together) one window at a time, starting
    from the Stage 2 schedule x_start. A window frees either some days (every barista) or some
    baristas (their whole week); everything outside it is fixed to the incumbent. Each solve is
    warm-started from the incumbent and only improvements are kept; the windows are re-ranked
    after every improvement, and windows of the same kind that share a day or barista with the
    improved one may be tried again. Then a whole-week polish (stage3_polish_time), also kept
    only if better.
    Returns (model, best x, log rows).
    """
    M = build_model(staff, avail, demand, cfg, use_u=True)   # fresh: fix_shifts() changed Stage 2's
    if len(M.lo) != len(x_start):
        raise RuntimeError("Stage 3 model does not match Stage 2's variables")
    costs = np.asarray(M.cost, dtype=float)
    lo0, hi0 = list(M.lo), list(M.hi)
    days = sorted(int(d) for d in avail.day.unique())
    fix = [(i, key[1], key[2]) for key, i in M.idx.items()
           if key[0] in STAGE3_FIXABLE and len(key) >= 3]       # (index, barista, day)

    best = np.asarray(x_start, dtype=float).copy()
    best_obj = float(costs @ best)
    deadline = time.monotonic() + cfg.stage3_time
    tried, log = set(), []
    print(f"Stage 3: break-aware repair, up to {cfg.stage3_time:.0f}s "
          f"({cfg.stage3_per_window:.0f}s per window, absolute gap {cfg.stage3_abs_gap:g}); "
          f"start objective {best_obj:.2f}")

    def attempt(window, label, targeted, time_limit):
        nonlocal best, best_obj
        kind, members = window
        lo, hi = lo0.copy(), hi0.copy()
        if kind != "week":              # "week" = the polish: everything free
            for i, b, d in fix:
                if (d if kind == "day" else b) not in members:
                    lo[i] = hi[i] = float(round(best[i]))
        M.lo, M.hi = lo, hi
        started = time.monotonic()
        res = M.solve(time_limit, 0.0, disp=not cfg.quiet,
                      x0=best if M.warm_start_available else None, abs_gap=cfg.stage3_abs_gap)
        cand = float(costs @ res.x) if res.x is not None else np.nan
        improved = res.x is not None and cand < best_obj - 1e-6
        log.append({
            "window": label,
            "shortage_targeted": round(targeted, 2),
            "objective_before": round(best_obj, 3),
            "objective_found": round(cand, 3) if res.x is not None else None,
            "improved": improved,
            "seconds": round(time.monotonic() - started, 1),
            "solver_message": res.message,
        })
        gain = best_obj - cand if improved else 0.0
        if improved:
            print(f"Stage 3 {label}: {best_obj:.2f} -> {cand:.2f}")
            best, best_obj = res.x.copy(), cand
        else:
            print(f"Stage 3 {label}: no improvement ({best_obj:.2f})")
        return gain

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining < 2.0:
                print("Stage 3: time limit reached.")
                break
            windows, pen, target = stage3_windows(M, best, avail, demand, days, cfg.stage3_donors,
                                                  cfg.stage3_barista_group)
            window = next((w for w in windows if w not in tried), None)
            if window is None:
                print("Stage 3: every candidate window was tried without improvement.")
                break
            tried.add(window)
            kind, members = window
            label = ("days " + "+".join(DAYS[d] for d in sorted(members)) if kind == "day"
                     else "baristas " + ", ".join(sorted(members)))
            gain = attempt(window, label, target[window], min(cfg.stage3_per_window, remaining))
            # windows of the same kind sharing a day / barista with this one now start from a
            # different schedule, so they are worth another try; the rest keep their verdict, so
            # the search moves on instead of re-running the same failed windows. A gain below the
            # solve tolerance (e.g. a break nudged one block) re-opens nothing.
            if gain >= cfg.stage3_abs_gap:
                tried = {w for w in tried if not (w[0] == kind and (w[1] & members))}

        if cfg.stage3_polish_time > 0:
            attempt(("week", None), "whole week (polish)", sum(shortage_by_day(M, best).values()),
                    cfg.stage3_polish_time)
    finally:
        M.lo, M.hi = lo0, hi0

    return M, best, log


def write_stage3_report(outdir, before, after, cap_before, cap_after, log):
    """stage3_summary.csv (Stage 2 vs Stage 3) and stage3_windows.csv (one row per window)."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for stage, m, cap in (("stage2", before, cap_before), ("stage3", after, cap_after)):
        rows.append({"stage": stage, **m, "headcount_short_blocks": cap[0],
                     "short_blocks_at_cap": cap[1]})
    rows.append({"stage": "change", **{k: after[k] - before[k] for k in before},
                 "headcount_short_blocks": cap_after[0] - cap_before[0],
                 "short_blocks_at_cap": cap_after[1] - cap_before[1]})
    pd.DataFrame(rows).to_csv(out / "stage3_summary.csv", index=False)
    pd.DataFrame(log, columns=["window", "shortage_targeted", "objective_before",
                               "objective_found", "improved", "seconds", "solver_message"]
                 ).to_csv(out / "stage3_windows.csv", index=False)

    print("\nStage 3 before/after:")
    labels = [("objective", "objective"),
              ("headcount_shortage_person_hours", "headcount short (person-h)"),
              ("skill_shortage_point_hours", "skill short (point-h)"),
              ("experienced_shortage_person_hours", "no experienced (person-h)"),
              ("trainee_without_mentor_person_hours", "trainee w/o mentor (person-h)"),
              ("minimum_hours_shortfall_total", "min-hours shortfall (h)"),
              ("total_paid_hours", "total paid hours")]
    print(f"    {'':<32}{'Stage 2':>12}{'Stage 3':>12}")
    for k, lab in labels:
        print(f"    {lab:<32}{before[k]:>12.2f}{after[k]:>12.2f}")
    print(f"    {'headcount-short blocks':<32}{cap_before[0]:>12}{cap_after[0]:>12}")
    print(f"    {'  ... already at the cap n_max':<32}{cap_before[1]:>12}{cap_after[1]:>12}")
    print(f"wrote {out}/stage3_summary.csv, stage3_windows.csv")


def extract(M: Builder, res, staff, avail):
    n = avail.groupby("day").h.max().to_dict()
    sol = {}

    for b in staff.barista_id:
        for d in n:
            def values(name):
                return np.array(
                    [
                        round(res.x[M.idx[(name, b, d, h)]])
                        if (name, b, d, h) in M.idx
                        else 0
                        for h in range(1, n[d] + 1)
                    ],
                    dtype=int,
                )

            sol[b, d] = {
                "x": values("x"),
                "r": values("r"),
                "m": values("m"),
            }

    return sol

def fix_shifts(M: Builder, sol):
    """
    Stage 2 Optimization: lock every shift (start/end/x) from stage 1 so only break times can move.
    """
    for (b, d), s in sol.items():
        x = s["x"]
        on = np.flatnonzero(x)
        y, e = np.zeros_like(x), np.zeros_like(x)

        if len(on):
            y[on[0]] = 1
            e[on[-1]] = 1
        
        for h in range(1, len(x) + 1):
            for nm, arr in (("x", x), ("y", y), ("e", e)):
                i = M.idx[(nm, b, d, h)]
                M.lo[i] = M.hi[i] = float(arr[h - 1])

def tables(sol, staff, avail, rest_minutes=10):
    """
    long schedule (one row per worked block), shift summary, paid hours.
    A rest break is shown as its actual window, e.g. "3:30pm-3:40pm" (start of its block).
    """
    lab = {(d, h): (m, l) for d, h, m, l in avail[["day", "h", "start_min", "time"]]
           .drop_duplicates().itertuples(index=False)}
    long_rows, shift_rows = [], []

    for (b, d), s in sol.items():
        idxs = np.flatnonzero(s["x"])
        if len(idxs) == 0:
            continue

        for i in idxs:
            h = i + 1
            status = "MEAL" if s["m"][i] else "REST" if s["r"][i] else "WORK"
            long_rows.append(dict(barista_id=b, day=d, day_name=DAYS[d], h=h, time=lab[d, h][1], status=status))
        
        first, last = idxs[0] + 1, idxs[-1] + 1
        rests   = [f"{lab[d, i + 1][1]}-{_fmt(lab[d, i + 1][0] + rest_minutes)}"
                   for i in np.flatnonzero(s["r"])]
        meal    = [lab[d, i + 1][1] for i in np.flatnonzero(s["m"])]
        shift_rows.append(dict(barista_id=b, day=d, day_name=DAYS[d], start=lab[d, first][1],
                               end=_fmt(lab[d, last][0] + 30), rest_breaks=", ".join(rests),
                               meal_break=", ".join(meal),
                               paid_hours=(len(idxs) - s["m"].sum()) / 2))
    
    long = pd.DataFrame(long_rows, columns=["barista_id", "day", "day_name", "h", "time", "status"])
    shifts = pd.DataFrame(shift_rows, columns=["barista_id", "day", "day_name", "start", "end", "rest_breaks",
                                               "meal_break", "paid_hours"])
    shifts = shifts.sort_values(["day", "start", "barista_id"], ignore_index=True)
    return long, shifts

def grids(long, avail):
    """
    per-day grid: rows = time, columns = baristas, cells W / r (rest) / M (meal)
    """
    sym = {"WORK": "W", "REST": "r", "MEAL": "M"}
    out = {}
    for d, name in enumerate(DAYS):
        times = avail[avail.day == d].drop_duplicates("h").sort_values("h")["time"].tolist()
        g = long[long.day == d].assign(s=lambda df: df.status.map(sym))
        grid = g.pivot(index="time", columns="barista_id", values="s").reindex(times).fillna("")
        out[name] = grid
    
    return out

def check_solution(sol, staff, avail, cfg: Config, shifts_only=False):
    """
    Independent re-check of every rule on the final schedule. Returns list of violations.

    shifts_only=True skips the break rules (used to vet a schedule that has no breaks yet, before
    the break-optimization pass); the meal break that every shift over 5 h needs is assumed
    when counting paid hours.
    """
    errs = []
    A = availability_dict(avail)
    t_abs = {(d, h): t for d, h, t in avail[["day", "h", "t_abs"]].itertuples(index=False)}
    days_n = avail.groupby("day").h.max().to_dict()
    K_after = rest_tail_blocks(cfg)
    total_paid = 0.0

    for b in staff.barista_id:
        ends, starts, paid, ndays = {}, {}, 0.0, 0

        for d, nb in days_n.items():
            x, r, m = sol[b, d]["x"], sol[b, d]["r"], sol[b, d]["m"]

            if x.sum() == 0:
                if r.sum() or m.sum():
                    errs.append(f"{b} d{d}: break without shift")
                continue

            ndays += 1
            on = np.flatnonzero(x)
            s0, e0 = on[0], on[-1]
            L = e0 - s0 + 1
            tag = f"{b} {DAYS[d]}"

            if len(on) != L:
                errs.append(f"{tag}: shift not continuous")
            if not cfg.min_shift_blocks <= L <= cfg.max_shift_blocks:
                errs.append(f"{tag}: shift length {L} blocks")
            if any(not A[b, d, i + 1] for i in on):
                errs.append(f"{tag}: works outside availability")

            # breaks
            if not shifts_only:
                brk = r + m
                if (brk > 1).any():
                    errs.append(f"{tag}: rest and meal in same block")
                if brk[s0] or brk[e0]:
                    errs.append(f"{tag}: break at edge of shift")
                if any(brk[i] and brk[i + 1] for i in range(nb - 1)):
                    errs.append(f"{tag}: back-to-back breaks")

                # 3-hour rule (a duty-free meal also ends a stretch of work)
                if any((x - r - m)[i:i + 7].sum() > 6 for i in range(nb - 6)):
                    errs.append(f"{tag}: >3h without a break")
                for i in np.flatnonzero(r):     # after a rest: rest of its block + K_after blocks
                    later = [j for j in np.flatnonzero(brk) if j > i]
                    run = (later[0] - i - 1) if later else (e0 - i)
                    if run > K_after:
                        errs.append(f"{tag}: >3h of work after the rest at block {i + 1}")

                need_r = 0 if L <= 6 else 1 if L <= 13 else 2
                if r.sum() != need_r:
                    errs.append(f"{tag}: {r.sum()} rest breaks, expected {need_r}")
                if m.sum() != (1 if L > 10 else 0):
                    errs.append(f"{tag}: meal-break count {m.sum()} for L={L}")
                if m.sum() and not any(4 <= i - s0 <= 10 for i in np.flatnonzero(m)):
                    errs.append(f"{tag}: meal break outside 2-5h window")
                if m.sum() and any(e0 - i > 10 for i in np.flatnonzero(m)):
                    errs.append(f"{tag}: >5h of work after the meal break")

            starts[d], ends[d] = t_abs[d, s0 + 1], t_abs[d, e0 + 1] + 0.5
            meals = m.sum() if not shifts_only else (1 if L > 10 else 0)
            paid += (len(on) - meals) / 2
        for d in ends:
            nxt = next_day(d, days_n, cfg)
            if nxt is None:
                continue
            d2, offset = nxt
            if d2 in starts and starts[d2] + offset - ends[d] < cfg.min_rest_hours - 1e-9:
                errs.append(f"{b} {DAYS[d]}->{DAYS[d2]}: rest {starts[d2] + offset - ends[d]:.1f}h")

        if ndays > cfg.max_work_days: errs.append(f"{b}: {ndays} work days")
        if paid > cfg.max_weekly_hours + 1e-9: errs.append(f"{b}: {paid} paid hours")

        row = staff[staff.barista_id == b].iloc[0]
        if paid > row.req_max + 1e-6: errs.append(f"{b}: paid {paid} > requested max {row.req_max}")
        total_paid += paid

    if cfg.max_total_paid_hours is not None and total_paid > cfg.max_total_paid_hours + 1e-6:
        errs.append(f"total paid {total_paid} > weekly budget {cfg.max_total_paid_hours}")

    return errs

def report(M, res, sol, staff, avail, shifts):
    val = lambda k: res.x[M.idx[k]]
    print(f"\nstatus: {res.status} ({res.message})")
    print(f"objective: {res.fun:.2f}\tmip gap: {getattr(res, 'mip_gap', float('nan')):.4f}")
 
    paid = shifts.groupby("barista_id").paid_hours.sum()
    days = shifts.groupby("barista_id").day.nunique()
    hrs = staff.set_index("barista_id")[["skill", "req_raw", "req_min", "req_max"]].copy()

    hrs["paid"] = paid
    hrs["days"] = days
    hrs = hrs.fillna(0)

    hrs["shortfall"] = [round(val(("v", b)), 2) for b in hrs.index]

    print("\nPaid hours vs request")
    print(hrs.to_string())
    print(f"\nTOTAL paid hours: {hrs.paid.sum():.1f}")
 
    kinds = {"sN": "headcount", "sS": "skill", "sE": "no experienced",
             "sNr": "headcount (rest window)", "sSr": "skill (rest window)",
             "sEr": "no experienced (rest window)",
             "sT": "trainee without mentor", "sTr": "trainee without mentor (rest window)"}
    slack = []
    for key, i in M.idx.items():
        if key[0] in kinds and res.x[i] > 1e-6:
            d, h = key[1], key[2]
            t = avail[(avail.day == d) & (avail.h == h)].time.iloc[0]
            slack.append((DAYS[d], t, kinds[key[0]], round(res.x[i], 2)))
    
    print(f"\nCoverage gaps (slack > 0): {len(slack)}")
    for s in sorted(slack, key=lambda s: (DAYS.index(s[0]), s[1]))[:40]:
        print("   ", s)


# -----
# Load a previous schedule
# -----
def _norm(c):
    return "".join(ch for ch in str(c).lower() if ch.isalnum())

def _find_col(df, *names):
    cols = {_norm(c): c for c in df.columns}
    for n in names:
        if n in cols:
            return cols[n]
    return None

def _day_index(v):
    s = str(v).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    for i, name in enumerate(DAYS):
        if name.lower().startswith(s.lower()[:3]) and len(s) >= 3:
            return i
    raise ValueError(f"cannot read day {v!r}")

def read_schedule(path, staff: pd.DataFrame, avail: pd.DataFrame) -> dict:
    """
    Load a schedule written by this program (shifts.csv, stage1_shifts.csv, schedule_long.csv or the
    Shifts sheet of schedule.xlsx) or one edited by hand, and turn it into the same
    {(barista, day): {x, r, m}} structure the solver produces.
    """
    path = str(path)
    df = pd.read_excel(path, sheet_name="Shifts") if path.lower().endswith((".xlsx", ".xlsm")) else pd.read_csv(path)
    bcol = _find_col(df, "baristaid", "barista")
    dcol = _find_col(df, "dayname", "day")

    if bcol is None or dcol is None:
        raise ValueError("schedule file needs a barista column (barista_id) and a day column (day_name or day)")

    label_to_h, n = {}, avail.groupby("day").h.max().to_dict()
    for d, h, m in avail[["day", "h", "start_min"]].drop_duplicates().itertuples(index=False):
        label_to_h[d, int(m)] = h

    first_start = {d: g.start_min.min() for d, g in avail.groupby("day")}

    bid_of = {str(b): b for b in staff.barista_id}
    sol = {(b, d): dict(x=np.zeros(n[d], dtype=int), r=np.zeros(n[d], dtype=int), m=np.zeros(n[d], dtype=int))
           for b in staff.barista_id for d in n}
    
    problems = []
    rows = df.to_dict("records")

    if _find_col(df, "status") and _find_col(df, "time"): # schedule_long.csv: one row per block
        tcol = _find_col(df, "time")
        for r in rows:
            b, d = str(r[bcol]), _day_index(r[dcol])
            t = _to_minutes(str(r[tcol]))
            if t < first_start[d]:
                t += 1440   # a block after midnight

            if b not in bid_of:
                problems.append(f"barista {b!r} is not in the staff file")
            elif (d, t) not in label_to_h:
                problems.append(f"{b} {DAYS[d]}: {_fmt(t)} is not a time block that day")
            else:
                sol[bid_of[b], d]["x"][label_to_h[d, t] - 1] = 1
    
    else: # shifts.csv: one row per shift
        scol, ecol = _find_col(df, "start", "shiftstart"), _find_col(df, "end", "shiftend")
        if scol is None or ecol is None:
            raise ValueError("schedule file needs 'start' and 'end' columns (or time/status columns)")
        
        for r in rows:
            b, d = str(r[bcol]), _day_index(r[dcol])
            st, en = _to_minutes(str(r[scol])), _to_minutes(str(r[ecol]))
            if st < first_start[d]:
                st += 1440  # a shift starting after midnight

            if en <= st:
                en += 1440  # ends after midnight

            if b not in bid_of:
                problems.append(f"barista {b!r} is not in the staff file")
            elif (d, st) not in label_to_h or (d, en - BLOCK) not in label_to_h:
                problems.append(f"{b} {DAYS[d]} {_fmt(st)}-{_fmt(en)}: start/end is outside that day's time blocks")
            else:
                sol[bid_of[b], d]["x"][label_to_h[d, st] - 1:label_to_h[d, en - BLOCK]] = 1

    if problems:
        raise ValueError("Cannot use the schedule file:\n  " + "\n  ".join(problems[:30]))
    
    return sol

# Output

def write_outputs(outdir, sol, staff, avail, name="shifts.csv", full=True, rest_minutes=10):
    """
    Write the shift table (always) and, if full, the long table and Excel/CSV day grids.
    """
    long, shifts = tables(sol, staff, avail, rest_minutes=rest_minutes)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    if not full:
        for i, row in shifts.iterrows():
            length = int(sol[row.barista_id, row.day]["x"].sum())
            unpaid_meals = int(length > 10)
            shifts.at[i, "paid_hours"] = (length - unpaid_meals) / 2

    shifts.to_csv(out / name, index=False)

    if not full:
        return long, shifts
    
    long.to_csv(out / "schedule_long.csv", index=False)
    g = grids(long, avail)

    try:
        with pd.ExcelWriter(out / "schedule.xlsx") as xw:
            shifts.to_excel(xw, sheet_name="Shifts", index=False)
            for gname, grid in g.items():
                grid.to_excel(xw, sheet_name=gname)
        print(f"\nwrote {out}/schedule.xlsx, {name}, schedule_long.csv")

    except ImportError:
        for gname, grid in g.items():
            grid.to_csv(out / f"grid_{gname}.csv")
        print(f"\nwrote {out}/{name}, schedule_long.csv, grid_<day>.csv (install openpyxl for .xlsx)")

    return long, shifts

def write_slack_csv(M, res, avail, outdir, prefix="final", tol=1e-6):
    if res.x is None:
        print(f"Skipping {prefix} slack report: no solution available.")
        return

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    block_info = (
        avail[["day", "h", "start_min", "time"]]
        .drop_duplicates(["day", "h"])
        .set_index(["day", "h"])
    )

    # coverage slacks: "s?" = the part of the block after the rest window, "s?r" = the rest
    # window (first rest_minutes). duration_hours says how long each entry lasts, so
    # amount * duration_hours = person-hours (or skill-point-hours) short.
    labels = {
        "sN": ("headcount_shortage", "people"),
        "sNr": ("headcount_shortage_rest_window", "people"),
        "sS": ("skill_shortage", "skill_points"),
        "sSr": ("skill_shortage_rest_window", "skill_points"),
        "sE": ("experienced_shortage", "people"),
        "sEr": ("experienced_shortage_rest_window", "people"),
        "sT": ("trainee_without_mentor", "trainees"),
        "sTr": ("trainee_without_mentor_rest_window", "trainees"),
        "v": ("minimum_hours_shortfall", "hours"),
        "dev": ("target_hours_deviation", "hours"),
    }

    columns = [
        "variable",
        "type",
        "barista_id",
        "day",
        "day_name",
        "h",
        "time",
        "start_min",
        "amount",
        "unit",
        "duration_hours",
        "amount_hours",
        "weight",
        "objective_penalty",
    ]

    rows = []

    for key, i in M.idx.items():
        variable = key[0]

        if variable not in labels:
            continue

        amount = float(res.x[i])

        if amount <= tol:
            continue

        description, unit = labels[variable]
        weight = float(M.cost[i])
        is_coverage = variable in SLACK_NAMES
        duration = M.slack_hours.get(variable, BLOCK / 60) if is_coverage else None

        row = {
            "variable": variable,
            "type": description,
            "barista_id": "",
            "day": None,
            "day_name": "",
            "h": None,
            "time": "",
            "start_min": None,
            "amount": amount,
            "unit": unit,
            "duration_hours": duration,
            "amount_hours": amount * duration if is_coverage else None,
            "weight": weight,
            "objective_penalty": amount * weight,
        }

        if is_coverage:
            day, h = int(key[1]), int(key[2])
            block = block_info.loc[(day, h)]

            row.update({
                "day": day,
                "day_name": DAYS[day],
                "h": h,
                "time": block["time"],
                "start_min": float(block["start_min"]),
            })
        else:
            row["barista_id"] = key[1]

        rows.append(row)

    details = pd.DataFrame(rows, columns=columns)

    details = details.sort_values(
        ["day", "start_min", "type", "barista_id"],
        na_position="last",
        ignore_index=True,
    )

    summary = (
        details.groupby(
            ["variable", "type", "unit"],
            as_index=False,
        )
        .agg(
            positive_entries=("amount", "size"),
            total_amount=("amount", "sum"),
            total_amount_hours=("amount_hours", "sum"),
            largest_amount=("amount", "max"),
            total_penalty=("objective_penalty", "sum"),
        )
    )

    details_path = outdir / f"{prefix}_slack_details.csv"
    summary_path = outdir / f"{prefix}_slack_summary.csv"

    details.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"\nWrote {details_path}")
    print(f"Wrote {summary_path}")
    print(f"Positive slack/deviation entries: {len(details)}")

def export_manager_summary(
    M,
    res,
    staff,
    avail,
    cfg,
    shifts,
    errs,
    run_metrics,
    run_started,
    *,
    final_is_stage2,
    shifts_only=False,
):
    paid = (
        shifts.groupby("barista_id")["paid_hours"]
        .sum()
        .reindex(staff.barista_id, fill_value=0.0)
    )

    schedule_metrics = {
        "total_paid_hours": float(paid.sum()),
        "employees_total": int(len(staff)),
        "employees_scheduled": int((paid > 1e-6).sum()),
        "employees_with_zero_hours": int((paid <= 1e-6).sum()),
        "total_shifts": int(len(shifts)),
        "hard_rule_violations": int(len(errs)),
        "rule_check_scope": (
            "Shift rules only; break rules not checked"
            if shifts_only
            else "Implemented independent shift and break checks"
        ),
        "schedule_status": (
            "PROVISIONAL: breaks not placed"
            if shifts_only
            else (
                "CHECK FAILED"
                if errs
                else "Implemented checks passed; review coverage shortages"
            )
        ),
    }

    metrics = dict(run_metrics)
    metrics.update({
        "total_runtime_seconds":
            time.perf_counter() - run_started,
        "configured_stage1_budget_seconds": float(cfg.time_limit),
        "configured_passes": int(cfg.passes),
        "configured_per_solve_min_seconds": float(cfg.per_solve_min),
        "configured_per_solve_max_seconds": float(cfg.per_solve_max),
        "configured_stage2_budget_seconds": float(cfg.time_limit2),
        "configured_stage3_budget_seconds": float(cfg.stage3_time),
        "configured_relative_gap": float(cfg.gap),
        "total_solver_calls": sum(
            metrics.get(name) or 0
            for name in (
                "stage1_solver_calls",
                "stage2_solver_calls",
                "stage3_solver_calls",
                "single_stage_solver_calls",
            )
        ),
    })

    write_manager_summary(
        M,
        res,
        cfg.outdir,
        block_hours=BLOCK / 60.0,
        schedule_metrics=schedule_metrics,
        run_metrics=metrics,
        final_is_stage2=final_is_stage2,
    )

def main(cfg: Config | None = None, argv: list[str] | None = None):
    """
    Command-line entry point. benchmark.py calls it with its own Config (cfg) and argument
    list (argv); from the command line both are None, so config.py and sys.argv are used.
    """
    run_started = time.perf_counter()

    ap = argparse.ArgumentParser(
        description="Weekly barista scheduling (see README.md)."
    )

    m = ap.add_argument_group("what to run")
    m.add_argument("--breaks-only", metavar="SCHEDULE", help="skip stage 1: keep the shifts in this schedule file "
                   "(shifts.csv / stage1_shifts.csv / schedule_long.csv / schedule.xlsx) and only optimize the breaks")
    m.add_argument("--stage1-only", action="store_true", help="choose shifts only; write stage1_shifts.csv and stop")
    m.add_argument("--repair", metavar="SCHEDULE", help="skip stage 1: start from the shifts in this schedule file, "
                   "place breaks (stage 2), then run stage 3, which may also move shifts (needs stage3_time > 0)")

    s = ap.add_argument_group("settings (all of them live in config.py)")
    s.add_argument("--show-config", action="store_true", help="print every setting and exit")

    a = ap.parse_args(argv)

    try:
        cfg = (cfg if cfg is not None else Config()).validate()
    except (KeyError, ValueError, OSError) as e:
        ap.error(str(e).strip("\"'"))
    if a.show_config:
        print(cfg.show())
        return
    if a.breaks_only and a.repair:
        ap.error("use either --breaks-only or --repair, not both")
    if (a.breaks_only or a.repair) and (a.stage1_only or cfg.single_stage):
        ap.error("--breaks-only / --repair cannot be combined with --stage1-only or single_stage")
    if a.repair and cfg.stage3_time <= 0:
        ap.error("--repair needs stage3_time > 0 in config.py")
    source = a.breaks_only or a.repair       # skip stage 1 and read the shifts from this file

    staff, avail, demand = load_inputs(cfg.staff_file, cfg.min_barista_file, cfg.min_skill_file, cfg)
    t0 = time.time()
    outdir = Path(cfg.outdir)

    run_mode = (
        "breaks_only"
        if a.breaks_only
        else "repair" if a.repair
        else (
            "single_stage"
            if cfg.single_stage
            else "stage1_only" if a.stage1_only else "full"
        )
    )

    final_is_stage2 = False

    run_metrics = {
        "run_mode": run_mode,
        "stage1_runtime_seconds": None,
        "stage2_runtime_seconds": None,
        "single_stage_runtime_seconds": None,
        "stage1_solver_calls": None,
        "stage2_solver_calls": None,
        "single_stage_solver_calls": None,
        "passes_started": None,
        "passes_completed": None,
        "stage1_objective": None,
        "stage2_objective": None,
        "stage3_runtime_seconds": None,
        "stage3_solver_calls": None,
        "stage3_windows": None,
        "stage3_improvements": None,
        "stage3_objective": None,
        "stage2_headcount_shortage_person_hours": None,
        "short_blocks_at_cap": None,
        "source_schedule": (
            str(source) if source else None
        ),
    }

    if source:
        # ---- stage 2 only: shifts come from the given schedule ----
        sol1 = read_schedule(source, staff, avail)
        n_sh = sum(1 for s in sol1.values() if s["x"].any())
        print(f"Loaded {n_sh} shifts from {source}")

        bad = check_solution(sol1, staff, avail, cfg, shifts_only=True)
        if bad:
            print(f"The schedule breaks {len(bad)} hard rule(s), so no break plan can exist for it:")
            for e in bad[:30]:
                print("   ", e)
            sys.exit(1)

        M = build_model(staff, avail, demand, cfg, use_u=True)
        fix_shifts(M, sol1)
        print(f"model: {len(M.lo)} variables ({sum(M.integ)} integer), {len(M.lb)} constraints")
        print("Stage 2: placing breaks with the given shifts fixed...")

        res = M.solve(cfg.time_limit2, cfg.gap, disp=not cfg.quiet)

        final_is_stage2 = True
        run_metrics.update({
            "stage2_runtime_seconds": M.solve_seconds,
            "stage2_solver_calls": M.solver_calls,
        })

        if res.x is None:
            print(f"No break plan found: {res.message}")
            sys.exit(1)
        run_metrics["stage2_objective"] = float(res.fun)
    else:
        # ---- stage 1: shifts, hours, coverage, feasible breaks (no break-position term) ----
        if cfg.single_stage:
            M = build_model(staff, avail, demand, cfg, use_u=True)
        elif cfg.break_aware_stage1:
            M = build_model(staff, avail, demand, cfg, use_u=False)
        else:
            M = build_shift_model(staff, avail, demand, cfg)
        print(f"model: {len(M.lo)} variables ({sum(M.integ)} integer), {len(M.lb)} constraints, "
              f"built in {time.time() - t0:.1f}s")
        if cfg.single_stage:
            print("Single-stage solve...")
        elif cfg.break_aware_stage1:
            print("Stage 1: choosing shifts and feasible breaks...")
        else:
            print("Stage 1: choosing shifts (shift-only model)...")

        res = (M.solve(cfg.time_limit, cfg.gap, disp=not cfg.quiet)
               if cfg.single_stage else solve_shift_days(M, avail, cfg))

        if cfg.single_stage:
            run_metrics.update({
                "single_stage_runtime_seconds": M.solve_seconds,
                "single_stage_solver_calls": M.solver_calls,
            })
        else:
            run_metrics.update({
                "stage1_runtime_seconds": M.solve_seconds,
                "stage1_solver_calls": M.solver_calls,
                "passes_started": M.passes_started,
                "passes_completed": M.passes_completed,
                "stage1_objective": (
                    float(res.fun) if res.x is not None else None
                ),
            })
        
        if res.x is None:
            print(f"No solution found: {res.message}")
            sys.exit(1)

        print(f"Stage 1 done: status {res.status} ({res.message.split('(')[-1].rstrip(')')}), "
              f"gap {getattr(res, 'mip_gap', float('nan')):.3f}")

        sol1 = extract(M, res, staff, avail)
        if not cfg.single_stage:
            write_slack_csv(M, res, avail, outdir, prefix="stage1")

            _, stage1_shifts = write_outputs(
                outdir,
                sol1,
                staff,
                avail,
                name="stage1_shifts.csv",
                full=False,
                rest_minutes=cfg.rest_minutes,
            )

            print(f"saved stage-1 shifts to {outdir}/stage1_shifts.csv "
                  f"(re-run later with --breaks-only {outdir}/stage1_shifts.csv)")
            
            if a.stage1_only:
                errs = check_solution(
                    sol1, staff, avail, cfg, shifts_only=True
                )

                export_manager_summary(
                    M,
                    res,
                    staff,
                    avail,
                    cfg,
                    stage1_shifts,
                    errs,
                    run_metrics,
                    run_started,
                    final_is_stage2=False,
                    shifts_only=True,
                )
                return

            # ---- stage 2: lock the shifts, re-solve with the break-position term ----
            M2 = build_model(staff, avail, demand, cfg, use_u=True)
            fix_shifts(M2, sol1)

            print("Stage 2: placing breaks with shifts fixed...")

            res2 = M2.solve(cfg.time_limit2, cfg.gap, disp=not cfg.quiet)

            run_metrics.update({
                "stage2_runtime_seconds": M2.solve_seconds,
                "stage2_solver_calls": M2.solver_calls,
            })

            if res2.x is not None:
                M, res = M2, res2
                final_is_stage2 = True
                run_metrics["stage2_objective"] = float(res2.fun)
            else:
                print("Stage 2 found no break plan. Shift-only output is provisional, NOT a valid final schedule.")
                print(res2.message)
                sys.exit(1)

    # exact final numbers: with the schedule fixed, re-solve for the smallest slack values
    if final_is_stage2:
        x_exact = exact_slacks(M, res.x, cfg)
        res.fun = float(np.dot(np.asarray(M.cost, dtype=float), x_exact))
        res.x = x_exact
        run_metrics["stage2_objective"] = res.fun

    # ---- stage 3: break-aware repair of the stage 2 schedule ----
    if final_is_stage2 and not a.breaks_only and cfg.stage3_time > 0:
        write_slack_csv(M, res, avail, outdir, prefix="stage2")
        before = schedule_metrics(M, res.x)
        cap_before = cap_diagnostic(M, res.x, avail, demand)
        M3, x3, log = repair_breaks(staff, avail, demand, cfg, res.x)
        x3 = exact_slacks(M3, x3, cfg)
        after = schedule_metrics(M3, x3)
        cap_after = cap_diagnostic(M3, x3, avail, demand)
        n_better = sum(r["improved"] for r in log)
        run_metrics.update({
            "stage3_runtime_seconds": M3.solve_seconds,
            "stage3_solver_calls": M3.solver_calls,
            "stage3_windows": len(log),
            "stage3_improvements": n_better,
            "stage3_objective": after["objective"],
            "stage2_headcount_shortage_person_hours": before["headcount_shortage_person_hours"],
            "short_blocks_at_cap": cap_after[1],
        })
        sol3 = extract(M3, OptimizeResult(x=x3), staff, avail)
        errs3 = check_solution(sol3, staff, avail, cfg) if n_better else []
        if n_better and errs3:
            # should not happen (every window solve is the full model); keep stage 2 if it does
            print(f"Stage 3 schedule failed the rule check ({len(errs3)} violations); "
                  "keeping the stage 2 schedule.")
            for e in errs3[:10]:
                print("   ", e)
            after, cap_after = before, cap_before
        elif n_better:
            M, res = M3, OptimizeResult(
                x=x3, fun=after["objective"], status=1, success=False,
                message="Stage 3 windowed repair of the stage 2 schedule; no optimality certificate",
                mip_gap=np.nan, mip_dual_bound=np.nan)
            final_is_stage2 = False
        write_stage3_report(outdir, before, after, cap_before, cap_after, log)
        if cap_after[1] >= cfg.cap_diag_warn:
            print(f"Cap diagnostic: {cap_after[1]} of {cap_after[0]} headcount-short blocks already "
                  f"have n_max people on the floor; try max_extra_baristas = {cfg.max_extra_baristas + 1}.")
        else:
            print(f"Cap diagnostic: {cap_after[1]} of {cap_after[0]} headcount-short blocks are at the "
                  "cap n_max (few: raising max_extra_baristas is unlikely to help much).")

    sol = extract(M, res, staff, avail)
    long, shifts = write_outputs(outdir, sol, staff, avail, rest_minutes=cfg.rest_minutes)
    report(M, res, sol, staff, avail, shifts)
    write_slack_csv(M, res, avail, outdir, prefix="final")
    if final_is_stage2:
        print(
            "Overall: the final solver gap applies only to "
            "break placement with the supplied shifts fixed."
        )

    errs = check_solution(sol, staff, avail, cfg)
    print("\nIndependent rule check:", "ALL PASSED" if not errs else f"{len(errs)} VIOLATIONS")
    for e in errs[:30]:
        print("   ", e)

    export_manager_summary(
        M,
        res,
        staff,
        avail,
        cfg,
        shifts,
        errs,
        run_metrics,
        run_started,
        final_is_stage2=final_is_stage2,
    )

if __name__ == "__main__":
    main()