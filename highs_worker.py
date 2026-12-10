import sys

import numpy as np
import highspy

# HiGHS model status -> scipy.optimize.milp-style status code
_STATUS_CODES = {"kOptimal": 0, "kTimeLimit": 1, "kIterationLimit": 1, "kSolutionLimit": 1,
                 "kInterrupt": 1, "kInfeasible": 2, "kUnbounded": 3, "kUnboundedOrInfeasible": 3}


def run_highs(n, m, cost, lo, hi, lb, ub, a_start, a_index, a_value, integ,
              time_limit, gap, disp, x0=None, abs_gap=None):
    """
    Solve  min cost.x  s.t.  lb <= A x <= ub,  lo <= x <= hi,  x[integ] integer,
    with A given column-wise (a_start, a_index, a_value). x0 = optional warm start.
    gap = relative MIP gap; abs_gap = optional absolute MIP gap in objective points (HiGHS
    stops as soon as either gap is reached; None leaves HiGHS's default).
    Returns a dict with x (None if no schedule was found), fun, status, success, message,
    mip_gap and mip_dual_bound (HiGHS's proven lower bound).
    """
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(disp))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(gap))
    if abs_gap is not None:
        h.setOptionValue("mip_abs_gap", float(abs_gap))
    h.setOptionValue("presolve", "on")

    lp = highspy.HighsLp()
    lp.num_col_ = int(n)
    lp.num_row_ = int(m)
    lp.col_cost_ = np.asarray(cost, dtype=np.double)
    lp.col_lower_ = np.asarray(lo, dtype=np.double)
    lp.col_upper_ = np.asarray(hi, dtype=np.double)
    lp.row_lower_ = np.asarray(lb, dtype=np.double)
    lp.row_upper_ = np.asarray(ub, dtype=np.double)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = int(n)
    lp.a_matrix_.num_row_ = int(m)
    lp.a_matrix_.start_ = np.asarray(a_start, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(a_index, dtype=np.int32)
    lp.a_matrix_.value_ = np.asarray(a_value, dtype=np.double)
    kint, kcont = highspy.HighsVarType.kInteger, highspy.HighsVarType.kContinuous
    integ = np.asarray(integ, dtype=bool)
    lp.integrality_ = [kint if i else kcont for i in integ]
    h.passModel(lp)

    if x0 is not None:
        start = np.asarray(x0, dtype=float).copy()
        start[integ] = np.round(start[integ])
        start = np.clip(start, np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
        sol = highspy.HighsSolution()
        sol.col_value = start.tolist()
        sol.value_valid = True
        h.setSolution(sol)

    h.run()
    status = h.getModelStatus()
    info = h.getInfo()
    has_x = info.primal_solution_status == 2        # 2 = feasible solution available

    MS = highspy.HighsModelStatus
    code = next((c for nm, c in _STATUS_CODES.items() if getattr(MS, nm, None) == status), 4)

    return dict(
        x=np.array(h.getSolution().col_value, dtype=float) if has_x else None,
        fun=float(info.objective_function_value) if has_x else np.nan,
        status=code,
        success=code == 0,
        message=f"{h.modelStatusToString(status)} (HiGHS via highspy)",
        mip_gap=float(info.mip_gap) if has_x else np.nan,
        mip_dual_bound=float(getattr(info, "mip_dual_bound", np.nan)),
    )


def main(inp, out):
    d = np.load(inp)
    res = run_highs(
        int(d["n"]), int(d["m"]), d["cost"], d["lo"], d["hi"], d["lb"], d["ub"],
        d["a_start"], d["a_index"], d["a_value"], d["integ"],
        float(d["time_limit"]), float(d["gap"]), bool(d["disp"]),
        x0=d["x0"] if bool(d["has_x0"]) else None,
        abs_gap=float(d["abs_gap"]) if "abs_gap" in d.files and float(d["abs_gap"]) >= 0 else None,
    )
    has_x = res["x"] is not None
    np.savez(
        out,
        has_x=has_x,
        x=res["x"] if has_x else np.empty(0),
        fun=res["fun"], status=res["status"], success=res["success"],
        message=np.array(res["message"]),
        mip_gap=res["mip_gap"], mip_dual_bound=res["mip_dual_bound"],
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
