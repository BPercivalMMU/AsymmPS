"""
Enumerate all Z3 solutions to the modular-invariance constraints for the basis vector

A = (n1,n2,n3,n4,n5,n6) | (b1,b2,a1,a2,a3,a4,c1,c2,c3,c4,b3,b4) ; (k1,k2,k3)

All entries are in {0,1}.

n1,...,n6 give the holomorphic shifts- fixed by supercurrent so A(y)=A(w)

B determines how many hidden fermions are periodic.
B=2 gives all the possibilities so B=4 not required

- Solutions are grouped by (N_M, M_canon, N_as_canon, N_D) where (M_canon, N_as_canon)
  are defined up to permutations of the 3 torus directions.

Outputs (per B):
- solutions_raw_B_{B}.csv
- solutions_processed_B_{B}.csv
- solutions_processed_B_{B}_collapsed_by_ND.csv
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
from z3 import Int, Ints, Solver, Or, sat


# -----------------------------
# Configuration
# -----------------------------
B_VALUES = [2]  # keep list form for future scans

RAW_CSV_TEMPLATE = "solutions_raw_B_{B}.csv"
PROCESSED_CSV_TEMPLATE = "solutions_processed_B_{B}.csv"

COLLAPSED_SUFFIX = "_collapsed_by_ND"
COLLAPSED_PROCESSED_CSV_TEMPLATE = "solutions_processed_B_{B}" + COLLAPSED_SUFFIX + ".csv"

# If True, include debug columns showing the representative's raw (M,N_as)
# and whether it matched the canon tuple.
WRITE_DEBUG_REP_STATS = False


# -----------------------------
# Helpers: tuple formatting/parsing
# -----------------------------
def tup3_str(t: Tuple[int, int, int]) -> str:
    return f"({t[0]}, {t[1]}, {t[2]})"


def parse_tup3_str(s: str) -> Tuple[int, int, int]:
    s2 = str(s).strip()
    if not (s2.startswith("(") and s2.endswith(")")):
        raise ValueError(f"Bad tuple string: {s}")
    parts = [p.strip() for p in s2[1:-1].split(",")]
    if len(parts) != 3:
        raise ValueError(f"Bad tuple string: {s}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


# -----------------------------
# String formatting of solutions
# -----------------------------
def raw_solution_str(sol: Dict[str, int]) -> str:
    n_tuple = (sol["n1"], sol["n2"], sol["n3"], sol["n4"], sol["n5"], sol["n6"])
    mid_tuple = (
        sol["b1"], sol["b2"],
        sol["a1"], sol["a2"], sol["a3"], sol["a4"],
        sol["c1"], sol["c2"], sol["c3"], sol["c4"],
        sol["b3"], sol["b4"],
    )
    k_tuple = (sol["k1"], sol["k2"], sol["k3"])
    return f"{n_tuple} {mid_tuple} {k_tuple}"


def parse_raw_solution_str(s: str) -> Dict[str, int]:
    parts = s.strip().split(") ")
    if len(parts) != 3:
        raise ValueError(f"Cannot parse solution_str: {s}")

    n_part = parts[0] + ")"
    mid_part = parts[1] + ")"
    k_part = parts[2]

    def parse_tuple_text(t: str) -> List[int]:
        t = t.strip()
        if not (t.startswith("(") and t.endswith(")")):
            raise ValueError(f"Bad tuple text: {t}")
        inner = t[1:-1].strip()
        if not inner:
            return []
        return [int(x.strip()) for x in inner.split(",")]

    n_vals = parse_tuple_text(n_part)
    mid_vals = parse_tuple_text(mid_part)
    k_vals = parse_tuple_text(k_part)

    if len(n_vals) != 6 or len(mid_vals) != 12 or len(k_vals) != 3:
        raise ValueError(f"Bad lengths parsing solution_str: {s}")

    names = (
        ["n1", "n2", "n3", "n4", "n5", "n6"] +
        ["b1", "b2", "a1", "a2", "a3", "a4", "c1", "c2", "c3", "c4", "b3", "b4"] +
        ["k1", "k2", "k3"]
    )
    vals = n_vals + mid_vals + k_vals
    return {k: v for k, v in zip(names, vals)}


# -----------------------------
# Canonicalization (M, Nas) with torus permutation
# -----------------------------
def canon_pair_with_perm(
    M_raw: Tuple[int, int, int],
    Nas_raw: Tuple[int, int, int],
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Canonicalize by sorting tori by M descending (stable by torus index),
    applying same permutation to Nas.
    """
    items = [
        (M_raw[0], Nas_raw[0], 0),
        (M_raw[1], Nas_raw[1], 1),
        (M_raw[2], Nas_raw[2], 2),
    ]
    items_sorted = sorted(items, key=lambda t: (-t[0], t[2]))
    M_c = (items_sorted[0][0], items_sorted[1][0], items_sorted[2][0])
    Nas_c = (items_sorted[0][1], items_sorted[1][1], items_sorted[2][1])
    perm = (items_sorted[0][2], items_sorted[1][2], items_sorted[2][2])
    return M_c, Nas_c, perm


# -----------------------------
# Modular invariance checker (matches solver constraints)
# -----------------------------
def check_MI(sol: Dict[str, int], B_value: int) -> bool:
    n12 = sol["n1"] + sol["n2"]
    n34 = sol["n3"] + sol["n4"]
    n56 = sol["n5"] + sol["n6"]

    a_sum = sol["a1"] + sol["a2"] + sol["a3"] + sol["a4"]
    b_sum = sol["b1"] + sol["b2"] + sol["b3"] + sol["b4"]
    c_sum = sol["c1"] + sol["c2"] + sol["c3"] + sol["c4"]

    k1, k2, k3 = sol["k1"], sol["k2"], sol["k3"]

    lhs1 = n34 + n56 - a_sum - 2 * k1
    lhs2 = n12 + n56 - b_sum - 2 * k2
    lhs3 = n12 + n34 - c_sum - 2 * k3
    lhs4 = 2 * (n12 + n34 + n56) - (a_sum + b_sum + c_sum) - 2 * (k1 + k2 + k3) - 2 * B_value

    return (lhs1 % 4 == 2) and (lhs2 % 4 == 2) and (lhs3 % 4 == 2) and (lhs4 % 8 == 6)


# -----------------------------
# Invariants computation
# -----------------------------
def compute_M_Nas_raw(sol: Dict[str, int]) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], int]:
    """
    Returns:
      M_raw, Nas_raw, N_M
    """
    b1, b2, b3, b4 = sol["b1"], sol["b2"], sol["b3"], sol["b4"]
    a1, a2, a3, a4 = sol["a1"], sol["a2"], sol["a3"], sol["a4"]
    c1, c2, c3, c4 = sol["c1"], sol["c2"], sol["c3"], sol["c4"]
    n1, n2, n3, n4, n5, n6 = sol["n1"], sol["n2"], sol["n3"], sol["n4"], sol["n5"], sol["n6"]

    # e_i = 1 if pair is (0,0) or (1,1); else 0
    e1 = int((b1 + c1) % 2 == 0)
    e2 = int((b2 + c2) % 2 == 0)
    e3 = int((a1 + c3) % 2 == 0)
    e4 = int((a2 + c4) % 2 == 0)
    e5 = int((a3 + b3) % 2 == 0)
    e6 = int((a4 + b4) % 2 == 0)

    N_M = 2 * (e1 + e2 + e3 + e4 + e5 + e6)
    M_raw = (2 * (e1 + e2), 2 * (e3 + e4), 2 * (e5 + e6))

    # asymmetric shifts: (pair equal) AND (n differs from that entry)
    as1 = int((b1 == c1) and (n1 != b1))
    as2 = int((b2 == c2) and (n2 != b2))
    as3 = int((a1 == c3) and (n3 != a1))
    as4 = int((a2 == c4) and (n4 != a2))
    as5 = int((a3 == b3) and (n5 != a3))
    as6 = int((a4 == b4) and (n6 != a4))
    Nas_raw = (as1 + as2, as3 + as4, as5 + as6)

    return M_raw, Nas_raw, N_M


def invariants_for_solution(sol: Dict[str, int]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    M_raw, Nas_raw, N_M = compute_M_Nas_raw(sol)
    M_c, Nas_c, _ = canon_pair_with_perm(M_raw, Nas_raw)

    k1, k2, k3 = sol["k1"], sol["k2"], sol["k3"]
    N_D = 3 - (k1 + k2 + k3)

    inv = {
        "N_M": int(N_M),
        "M_canon": tup3_str(M_c),
        "N_as_canon": tup3_str(Nas_c),
        "N_D": int(N_D),
        # raw invariants (used for rep selection; optionally written)
        "_M_raw": M_raw,
        "_Nas_raw": Nas_raw,
    }
    key = (inv["N_M"], inv["M_canon"], inv["N_as_canon"], inv["N_D"])
    return key, inv


# -----------------------------
# Ordering helpers
# -----------------------------
M_CANON_ORDER = [
    "(4, 4, 4)",
    "(4, 4, 0)",
    "(4, 2, 2)",
    "(4, 0, 0)",
    "(2, 2, 0)",
    "(0, 0, 0)",
]
M_CANON_RANK = {m: i for i, m in enumerate(M_CANON_ORDER)}


def m_rank(m_canon_str: str) -> int:
    return M_CANON_RANK.get(str(m_canon_str), 10_000)


def sort_processed_df(df_proc: pd.DataFrame) -> pd.DataFrame:
    def nd_sort_value(v: Any) -> int:
        if isinstance(v, int):
            return v
        if pd.isna(v):
            return -10_000
        s = str(v).strip()
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return -10_000
            vals = [int(x.strip()) for x in inner.split(",")]
            return max(vals)
        return int(v)

    totals = df_proc["N_as_canon"].apply(lambda s: sum(parse_tup3_str(str(s))))
    df_proc = df_proc.assign(N_as_total=totals)
    df_proc = df_proc.assign(M_rank=df_proc["M_canon"].apply(m_rank))
    df_proc = df_proc.assign(ND_sort=df_proc["N_D"].apply(nd_sort_value))

    df_proc = df_proc.sort_values(
        by=["M_rank", "N_as_total", "N_as_canon", "ND_sort", "N_M"],
        ascending=[True, True, True, True, False],
        kind="mergesort",
    ).drop(columns=["M_rank", "N_as_total", "ND_sort"])
    return df_proc


# -----------------------------
# Collapse by ND
# -----------------------------
def collapse_by_ND(
    df: pd.DataFrame,
    B_value: int,
    count_col: str = "Count",
    rep_col: str = "Representative",
    nd_col: str = "N_D",
) -> pd.DataFrame:
    group_cols = ["N_M", "M_canon", "N_as_canon"]

    rows: List[Dict[str, Any]] = []
    for _, g in df.groupby(group_cols, sort=False):
        nd_vals = sorted({int(x) for x in g[nd_col].astype(int).tolist()})
        nd_list_str = "[" + ", ".join(str(x) for x in nd_vals) + "]"

        out: Dict[str, Any] = {
            "N_M": int(g["N_M"].iloc[0]),
            "M_canon": str(g["M_canon"].iloc[0]),
            "N_as_canon": str(g["N_as_canon"].iloc[0]),
            "N_D": nd_list_str,
            count_col: int(g[count_col].astype(int).sum()),
        }

        max_nd = max(nd_vals) if nd_vals else -10_000
        gmax = g[g[nd_col].astype(int) == max_nd]
        rep = str(gmax[rep_col].iloc[0])
        out[rep_col] = rep

        # MI check on representative (must pass)
        rep_sol = parse_raw_solution_str(rep)
        if not check_MI(rep_sol, B_value):
            raise RuntimeError(
                "MI CHECK FAILED for collapsed representative.\n"
                f"B={B_value}\n"
                f"Group: N_M={out['N_M']}, M_canon={out['M_canon']}, N_as_canon={out['N_as_canon']}, N_D={out['N_D']}\n"
                f"Representative: {rep}\n"
            )

        rows.append(out)

    return pd.DataFrame(rows)


# -----------------------------
# Z3 model enumeration
# -----------------------------
def build_solver(B_value: int) -> Tuple[Solver, Dict[str, Int], List[Int]]:
    n1, n2, n3, n4, n5, n6 = Ints("n1 n2 n3 n4 n5 n6")
    a1, a2, a3, a4 = Ints("a1 a2 a3 a4")
    b1, b2, b3, b4 = Ints("b1 b2 b3 b4")
    c1, c2, c3, c4 = Ints("c1 c2 c3 c4")
    k1, k2, k3 = Ints("k1 k2 k3")
    B = Int("B")

    varmap: Dict[str, Int] = {
        "n1": n1, "n2": n2, "n3": n3, "n4": n4, "n5": n5, "n6": n6,
        "a1": a1, "a2": a2, "a3": a3, "a4": a4,
        "b1": b1, "b2": b2, "b3": b3, "b4": b4,
        "c1": c1, "c2": c2, "c3": c3, "c4": c4,
        "k1": k1, "k2": k2, "k3": k3,
        "B": B,
    }

    vars_all = list(varmap.values())
    s = Solver()

    for name, v in varmap.items():
        if name == "B":
            continue
        s.add(Or(v == 0, v == 1))
    s.add(B == B_value)

    n12 = n1 + n2
    n34 = n3 + n4
    n56 = n5 + n6

    a_sum = a1 + a2 + a3 + a4
    b_sum = b1 + b2 + b3 + b4
    c_sum = c1 + c2 + c3 + c4

    lhs1 = n34 + n56 - a_sum - 2 * k1
    lhs2 = n12 + n56 - b_sum - 2 * k2
    lhs3 = n12 + n34 - c_sum - 2 * k3
    lhs4 = 2 * (n12 + n34 + n56) - (a_sum + b_sum + c_sum) - 2 * (k1 + k2 + k3) - 2 * B

    s.add(lhs1 % 4 == 2)
    s.add(lhs2 % 4 == 2)
    s.add(lhs3 % 4 == 2)
    s.add(lhs4 % 8 == 6)

    return s, varmap, vars_all


def enumerate_all_solutions(
    base_solver: Solver,
    varmap: Dict[str, Int],
    vars_all: List[Int],
) -> List[Dict[str, int]]:
    sols: List[Dict[str, int]] = []
    s = base_solver
    while s.check() == sat:
        m = s.model()
        sol = {name: m.evaluate(v, model_completion=True).as_long() for name, v in varmap.items()}
        sols.append(sol)
        s.add(Or(*[v != m.evaluate(v, model_completion=True) for v in vars_all]))
    return sols


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    for B_value in B_VALUES:
        raw_csv_path = RAW_CSV_TEMPLATE.format(B=B_value)
        processed_csv_path = PROCESSED_CSV_TEMPLATE.format(B=B_value)

        base_solver, varmap, vars_all = build_solver(B_value=B_value)
        sols = enumerate_all_solutions(base_solver, varmap, vars_all)

        # stable raw ordering (reproducibility only)
        def sort_key(sol: Dict[str, int]) -> Tuple[int, Tuple[int, ...]]:
            n_tuple = (sol["n1"], sol["n2"], sol["n3"], sol["n4"], sol["n5"], sol["n6"])
            mid_tuple = (
                sol["b1"], sol["b2"],
                sol["a1"], sol["a2"], sol["a3"], sol["a4"],
                sol["c1"], sol["c2"], sol["c3"], sol["c4"],
                sol["b3"], sol["b4"],
            )
            k_tuple = (sol["k1"], sol["k2"], sol["k3"])
            bitsum = sum(n_tuple) + sum(mid_tuple) + sum(k_tuple)
            return (bitsum, n_tuple + mid_tuple + k_tuple)

        sols.sort(key=sort_key)

        # --- RAW CSV ---
        raw_rows: List[Dict[str, Any]] = []
        for sol in sols:
            if not check_MI(sol, B_value):
                raise RuntimeError(f"Internal error: Z3 returned a non-MI solution for B={B_value}: {raw_solution_str(sol)}")
            row = dict(sol)
            row["solution_str"] = raw_solution_str(sol)
            raw_rows.append(row)

        df_raw = pd.DataFrame(raw_rows)
        col_order = (
            ["n1", "n2", "n3", "n4", "n5", "n6"] +
            ["b1", "b2", "a1", "a2", "a3", "a4", "c1", "c2", "c3", "c4", "b3", "b4"] +
            ["k1", "k2", "k3", "B"] +
            ["solution_str"]
        )
        df_raw = df_raw[[c for c in col_order if c in df_raw.columns]]
        df_raw.to_csv(raw_csv_path, index=False)
        print(f"Wrote raw solutions CSV: {raw_csv_path}")

        # --- PROCESSED aggregation ---
        # We store candidate representatives per group so we can choose one whose RAW (M,Nas)
        # exactly equals the displayed CANON tuple.
        agg: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        for sol in sols:
            key, inv = invariants_for_solution(sol)
            rep_str = raw_solution_str(sol)
            M_raw, Nas_raw, _ = compute_M_Nas_raw(sol)

            if not check_MI(sol, B_value):
                raise RuntimeError(f"Internal error: a Z3 solution failed MI check (B={B_value}): {rep_str}")

            if key not in agg:
                agg[key] = {
                    "N_M": inv["N_M"],
                    "M_canon": inv["M_canon"],
                    "N_as_canon": inv["N_as_canon"],
                    "N_D": inv["N_D"],
                    "Count": 1,
                    "_candidates": [(rep_str, M_raw, Nas_raw)],
                }
            else:
                agg[key]["Count"] += 1
                agg[key]["_candidates"].append((rep_str, M_raw, Nas_raw))

        # Choose representative per group
        out_rows: List[Dict[str, Any]] = []
        for key, g in agg.items():
            M_canon = parse_tup3_str(g["M_canon"])
            Nas_canon = parse_tup3_str(g["N_as_canon"])

            # prefer a raw solution whose raw invariants match canon exactly
            chosen = None
            for (rep_str, M_raw, Nas_raw) in g["_candidates"]:
                if M_raw == M_canon and Nas_raw == Nas_canon:
                    chosen = (rep_str, M_raw, Nas_raw)
                    break

            # fallback: first candidate (still MI-valid)
            if chosen is None:
                chosen = g["_candidates"][0]

            rep_str, rep_M_raw, rep_Nas_raw = chosen

            # MI check (paranoia, but helpful)
            rep_sol = parse_raw_solution_str(rep_str)
            if not check_MI(rep_sol, B_value):
                raise RuntimeError(
                    "MI CHECK FAILED for processed representative.\n"
                    f"B={B_value}\n"
                    f"Group key={key}\n"
                    f"Representative={rep_str}\n"
                )

            row = {
                "N_M": g["N_M"],
                "M_canon": g["M_canon"],
                "N_as_canon": g["N_as_canon"],
                "N_D": g["N_D"],
                "Count": g["Count"],
                "Representative": rep_str,
            }

            if WRITE_DEBUG_REP_STATS:
                row["Rep_M_raw"] = tup3_str(rep_M_raw)
                row["Rep_N_as_raw"] = tup3_str(rep_Nas_raw)
                row["Rep_matches_canon"] = int(
                    (rep_M_raw == M_canon) and (rep_Nas_raw == Nas_canon)
                )

            out_rows.append(row)

        df_proc = pd.DataFrame(out_rows)
        df_proc = sort_processed_df(df_proc)
        df_proc.to_csv(processed_csv_path, index=False)
        print(f"Wrote processed/grouped CSV: {processed_csv_path}")

        # --- COLLAPSED by ND ---
        df_proc_collapsed = collapse_by_ND(
            df_proc,
            B_value=B_value,
            count_col="Count",
            rep_col="Representative",
            nd_col="N_D",
        )
        df_proc_collapsed = sort_processed_df(df_proc_collapsed)
        collapsed_path = COLLAPSED_PROCESSED_CSV_TEMPLATE.format(B=B_value)
        df_proc_collapsed.to_csv(collapsed_path, index=False)
        print(f"Wrote processed/grouped COLLAPSED CSV: {collapsed_path}")


if __name__ == "__main__":
    main()
