# src/merge_panel.py
from pathlib import Path
import argparse
import pandas as pd

def _z2(s):  # zero-pad 2-digit state FIPS
    return s.astype(str).str.zfill(2)

def make_labels(laus: pd.DataFrame, window=12, threshold=5.0, delta=0.5, mode="mean") -> pd.DataFrame:
    """
    Binary stability label (forward-looking):
      y=1 if avg unemployment over t+1..t+12 <= threshold AND |future_mean - current| < delta
      y=0 otherwise
    Also exports u_next12_avg and delta_pp (u_{t+12} - u_t).
    """
    df = laus.sort_values(["state_fips", "date"]).copy()
    df["unemp_rate_sa"] = pd.to_numeric(df["unemp_rate_sa"], errors="coerce")

    # future mean over t+1..t+12
    df["u_next12_avg"] = (
        df.groupby("state_fips")["unemp_rate_sa"]
          .transform(lambda s: s.shift(-1).rolling(window, min_periods=window).mean())
    )

    if mode == "all":
        fwd_max = (
            df.groupby("state_fips")["unemp_rate_sa"]
              .transform(lambda s: s.shift(-1).rolling(window, min_periods=window).max())
        )
        stable = (fwd_max <= threshold) & ((df["u_next12_avg"] - df["unemp_rate_sa"]).abs() < delta)
    else:  # mode == "mean"
        stable = (df["u_next12_avg"] <= threshold) & ((df["u_next12_avg"] - df["unemp_rate_sa"]).abs() < delta)

    # delta_pp = u_{t+12} - u_t
    df["u_t_plus_12"] = df.groupby("state_fips")["unemp_rate_sa"].shift(-12)
    df["delta_pp"] = df["u_t_plus_12"] - df["unemp_rate_sa"]

    df["label_stable"] = stable.astype("Int64")
    # drop rows without full future window
    df = df.dropna(subset=["u_next12_avg"]).reset_index(drop=True)
    return df

def _pick_claims(df_claims: pd.DataFrame) -> pd.DataFrame:
    """
    Prefer last-week-of-month claims if present (PDF intent).
    Otherwise use existing 'claims' or 'claims_sum'.
    Final column name = 'claims'.
    """
    c = df_claims.copy()
    if "claims_lastwk" in c.columns:
        c = c.rename(columns={"claims_lastwk": "claims"})
    elif "claims_sum" in c.columns and "claims" not in c.columns:
        c = c.rename(columns={"claims_sum": "claims"})
    if "claims" not in c.columns:
        # create empty if nothing matches (won't happen with your current files)
        c["claims"] = pd.NA
    return c[["state_fips", "date", "claims"]]

def main(args):
    root = Path(".")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load cleaned sources ---
    laus   = pd.read_csv(root / args.laus_csv,   parse_dates=["date"], dtype={"state_fips": str})
    jolts  = pd.read_csv(root / args.jolts_csv,  parse_dates=["date"], dtype={"state_fips": str})
    claims = pd.read_csv(root / args.claims_csv, parse_dates=["date"], dtype={"state_fips": str})

    for df in (laus, jolts, claims):
        df["state_fips"] = _z2(df["state_fips"])
        df.drop_duplicates(["state_fips","date"], inplace=True)

    # --- Compute labels from LAUS ---
    laus_lab = make_labels(
        laus, window=12, threshold=args.threshold, delta=args.delta, mode=args.mode
    )

    # --- Build base (LAUS-left per PDF) ---
    base = laus_lab[[
        "state_fips","date","state","unemp_rate_sa","u_next12_avg","delta_pp","label_stable"
    ]]

    # choose claims column (last-week preferred; else existing)
    claims_small = _pick_claims(claims)

    # --- Merge (LAUS-left) ---
    panel = (
        base
        .merge(jolts[["state_fips","date","jor"]], on=["state_fips","date"], how="left")
        .merge(claims_small,                     on=["state_fips","date"], how="left")
    )

    # Optional date windowing
    if args.min_date:
        panel = panel[panel["date"] >= pd.to_datetime(args.min_date)]
    if args.max_date:
        panel = panel[panel["date"] <= pd.to_datetime(args.max_date)]

    # Final tidy & order: put label last
    panel = panel.sort_values(["state_fips","date"]).reset_index(drop=True)
    panel["unemp_rate_sa"] = pd.to_numeric(panel["unemp_rate_sa"], errors="coerce")
    panel["u_next12_avg"]  = pd.to_numeric(panel["u_next12_avg"], errors="coerce")
    panel["jor"]           = pd.to_numeric(panel.get("jor"), errors="coerce")
    panel["claims"]        = pd.to_numeric(panel.get("claims"), errors="coerce")
    panel["label_stable"]  = panel["label_stable"].astype("Int64")

    cols = [
        "state_fips","state","date",
        "unemp_rate_sa","jor","claims",
        "u_next12_avg","delta_pp","label_stable"
    ]
    panel = panel[cols]

    out_path = out_dir / args.out_csv
    panel.to_csv(out_path, index=False)

    # Summary
    print(f"Wrote {panel.shape} → {out_path}")
    print("States:", panel["state_fips"].nunique())
    print("Date range:", panel["date"].min().date(), "→", panel["date"].max().date())
    print("Label positive rate:", (panel["label_stable"]==1).mean().round(3))
    print("NA% (jor, claims):", panel[["jor","claims"]].isna().mean().mul(100).round(2).to_dict())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--laus_csv", default="data_out/laus_clean.csv")
    ap.add_argument("--jolts_csv", default="data_out/jolts_clean.csv")
    ap.add_argument("--claims_csv", default="data_out/claims_monthly.csv")  # uses 'claims' or 'claims_lastwk'
    ap.add_argument("--out_dir", default="data_out")
    ap.add_argument("--out_csv", default="state_panel.csv")

    # Label params
    ap.add_argument("--mode", choices=["mean","all"], default="mean")
    ap.add_argument("--threshold", type=float, default=5.0)
    ap.add_argument("--delta", type=float, default=0.5)

    # Optional date filters
    ap.add_argument("--min_date", default=None)
    ap.add_argument("--max_date", default=None)

    args = ap.parse_args()
    main(args)