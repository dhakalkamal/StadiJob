# src/check_panel.py
from __future__ import annotations
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

EXPECTED_FIPS = {f"{i:02d}" for i in
                 [1,2,4,5,6,8,9,10,11,12,13,15,16,17,18,19,20,21,22,23,24,25,26,27,
                  28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,44,45,46,47,48,49,
                  50,51,53,54,55,56]}

LINE = "-" * 72

def pct(x: float) -> str:
    return f"{100*x:.2f}%"

def check_basics(df: pd.DataFrame, expect_states: int) -> list[str]:
    msgs = []
    print(LINE, "\nBASIC INFO")
    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    date_min, date_max = df["date"].min(), df["date"].max()
    print("Date range:", date_min.date(), "→", date_max.date())
    states_n = df["state_fips"].nunique()
    print("States:", states_n)
    if states_n < expect_states:
        msgs.append(f"[WARN] Only {states_n} states present (expected ≈ {expect_states}).")
    extra = set(df["state_fips"].unique()) - EXPECTED_FIPS
    if extra:
        msgs.append(f"[WARN] Unexpected FIPS present: {sorted(extra)}")
    return msgs

def check_duplicates(df: pd.DataFrame) -> list[str]:
    msgs = []
    print(LINE, "\nDUPLICATES")
    dups = df.duplicated(["state_fips","date"]).sum()
    print("Duplicate (state_fips,date) rows:", dups)
    if dups > 0:
        msgs.append(f"[FAIL] {dups} duplicate keys found.")
    return msgs

def check_missing(df: pd.DataFrame, must_have: list[str]) -> list[str]:
    msgs = []
    print(LINE, "\nMISSING VALUES")
    na = df.isna().mean().sort_values(ascending=False)
    print(na.to_string())
    for col in must_have:
        if col in df.columns and na[col] > 0:
            msgs.append(f"[FAIL] {pct(na[col])} missing in required column '{col}'.")
    return msgs

def check_date_continuity(df: pd.DataFrame, max_gaps_report=5) -> list[str]:
    msgs = []
    print(LINE, "\nDATE CONTINUITY (monthly per state)")
    gaps = []
    for st, g in df.groupby("state_fips"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
        miss = idx.difference(pd.DatetimeIndex(g["date"]))
        if len(miss) > 0:
            gaps.append((st, len(miss)))
    if gaps:
        gaps_sorted = sorted(gaps, key=lambda x: x[1], reverse=True)[:max_gaps_report]
        print("States with missing months (top few):", gaps_sorted)
        msgs.append(f"[WARN] {len(gaps)} states have gaps inside their span.")
    else:
        print("No internal gaps within each state’s date span.")
    return msgs

def check_label(df: pd.DataFrame) -> list[str]:
    msgs = []
    print(LINE, "\nLABEL DISTRIBUTION")
    if "label_stable" not in df.columns:
        msgs.append("[FAIL] 'label_stable' column is missing.")
        return msgs
    lab_na = df["label_stable"].isna().mean()
    lab_vals = sorted(df["label_stable"].dropna().unique().tolist())
    pos_rate = (df["label_stable"] == 1).mean()
    print("Values:", lab_vals, "  NA:", pct(lab_na), "  Positive rate:", round(pos_rate, 3))

    if not set(lab_vals).issubset({0,1}):
        msgs.append("[FAIL] 'label_stable' contains values other than 0/1.")
    if lab_na > 0:
        msgs.append(f"[WARN] {pct(lab_na)} label NAs (should be 0 for modeling table).")

    yr = df.assign(year=df["date"].dt.year).groupby("year")["label_stable"].mean()
    print("By year (positive rate, last 10 years):")
    print(yr.round(3).tail(10).to_string())
    return msgs

def check_ranges(df: pd.DataFrame) -> list[str]:
    msgs = []
    print(LINE, "\nVALUE RANGES (basic sanity)")
    checks = {
        "unemp_rate_sa": (0, 35),
        "jor": (0, 15),
        "claims": (0, None),  # None for no upper bound
    }
    for col, (lo, hi) in checks.items():
        if col not in df.columns: 
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        n = len(s.dropna())
        if n == 0:
            msgs.append(f"[WARN] '{col}' has no non-missing values.")
            continue
        lo_viol = (s < lo).sum() if lo is not None else 0
        hi_viol = (s > hi).sum() if hi is not None else 0
        print(f"{col}: n={n}, min={s.min()}, p50={s.median()}, p95={s.quantile(0.95)}, max={s.max()}  | "
              f"below_min={lo_viol}, above_max={hi_viol}")
        if lo is not None and lo_viol > 0:
            msgs.append(f"[WARN] {lo_viol} values below {lo} in '{col}'.")
        if hi is not None and hi_viol > 0:
            msgs.append(f"[WARN] {hi_viol} values above {hi} in '{col}'.")
    return msgs

def check_correlations(df: pd.DataFrame) -> None:
    print(LINE, "\nCORRELATIONS (Pearson; do NOT use future columns for modeling)")
    # Only current-month signals (safe)
    cols = [c for c in ["unemp_rate_sa","jor","claims"] if c in df.columns]
    if not cols:
        print("No numeric feature columns found for correlation.")
        return
    corr = df[cols].corr(method="pearson")
    print("Among features:\n", corr.round(3).to_string())
    # Point-biserial (Pearson with binary) vs label
    if "label_stable" in df.columns:
        lab = df["label_stable"]
        lab_corr = {}
        for c in cols:
            valid = df[[c, "label_stable"]].dropna()
            if len(valid) > 10:
                lab_corr[c] = valid[c].corr(valid["label_stable"])
        if lab_corr:
            print("Feature ↔ label_stable correlation:")
            for k, v in lab_corr.items():
                print(f"  {k:15s} {v:+.3f}")
    # FYI correlations with future info (for curiosity, not for modeling)
    if {"u_next12_avg","delta_pp"}.issubset(df.columns):
        cols2 = ["unemp_rate_sa","jor","claims","u_next12_avg","delta_pp"]
        print("\n(Info-only) corr including future columns:")
        print(df[cols2].corr(method="pearson").round(3).to_string())

def check_uniform_coverage(df: pd.DataFrame) -> list[str]:
    msgs = []
    print(LINE, "\nPER-STATE ROW COUNTS (should be similar with inner join)")
    counts = df.groupby("state_fips").size()
    print(counts.describe().round(1).to_string())
    if counts.min() < counts.median() * 0.8:
        msgs.append("[WARN] Some states have substantially fewer rows than the median.")
    return msgs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data_out/state_panel_model.csv")
    ap.add_argument("--expect_states", type=int, default=51, help="Expected unique states (50+DC).")
    ap.add_argument("--write_report", default=None, help="Optional path to write a text report.")
    args = ap.parse_args()

    path = Path(args.input)
    if not path.exists():
        print(f"[FAIL] File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path, parse_dates=["date"], dtype={"state_fips": str})
    df["state_fips"] = df["state_fips"].str.zfill(2)

    sections: list[str] = []
    out_msgs: list[str] = []

    # Run checks
    out_msgs += check_basics(df, args.expect_states)
    out_msgs += check_duplicates(df)
    out_msgs += check_missing(df, must_have=["unemp_rate_sa","jor","claims","label_stable"])
    out_msgs += check_date_continuity(df)
    out_msgs += check_label(df)
    out_msgs += check_ranges(df)
    out_msgs += check_uniform_coverage(df)
    check_correlations(df)

    print(LINE, "\nSUMMARY")
    if out_msgs:
        for m in out_msgs:
            print(m)
    else:
        print("All sanity checks passed with no warnings.")

    # Optional write-out
    if args.write_report:
        Path(args.write_report).parent.mkdir(parents=True, exist_ok=True)
        with open(args.write_report, "w") as f:
            # Re-run the prints into the file (simple re-exec of key stats)
            f.write("Panel sanity check report\n")
            f.write(LINE + "\n")
            f.write(f"Input: {path}\n")
            f.write(f"Rows: {len(df)}\n")
            f.write(f"States: {df['state_fips'].nunique()}\n")
            f.write(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}\n")
            f.write("\nMissing values (%):\n")
            f.write(df.isna().mean().round(4).to_string() + "\n")
            f.write("\nPer-state rows:\n")
            f.write(df.groupby('state_fips').size().describe().round(1).to_string() + "\n")
            f.write("\nLabel by year:\n")
            yr = df.assign(year=df["date"].dt.year).groupby("year")["label_stable"].mean()
            f.write(yr.round(3).to_string() + "\n")
            f.write("\nWarnings:\n")
            if out_msgs:
                for m in out_msgs: f.write(m + "\n")
            else:
                f.write("None\n")

if __name__ == "__main__":
    main()