from pathlib import Path
import pandas as pd

# --- tiny delimiter sniffer ---------------------------------------------------
def _read_any(path):
    path = Path(path)
    with path.open("r", errors="ignore") as f:
        first = f.readline()
    if "|" in first:
        sep = "|"
    elif "\t" in first:
        sep = "\t"
    elif "," in first:
        sep = ","
    else:
        sep = None  # fall back to whitespace

    if sep:
        return pd.read_csv(path, sep=sep, dtype=str)
    else:
        # handle arbitrary spacing
        return pd.read_csv(path, delim_whitespace=True, dtype=str, engine="python")

# --- public API ---------------------------------------------------------------
def load_laus(data_dir="data_raw"):
    data_dir = Path(data_dir)

    # read the three files
    area   = _read_any(data_dir / "la.area")
    series = _read_any(data_dir / "la.series")
    data   = _read_any(data_dir / "la.data.3.AllStatesS")

    # normalize cols
    for df in (area, series, data):
        df.columns = df.columns.str.strip().str.lower()

    # filter to unemployment rate + seasonally adjusted
    # (measure_code '03' is unemployment rate in LAUS)
    if "measure_code" not in series.columns or "seasonal" not in series.columns:
        raise RuntimeError("Unexpected la.series columns; expected 'measure_code' and 'seasonal'.")

    series_keep = series[(series["measure_code"] == "03") &
                         (series["seasonal"].str.upper() == "S")][["series_id"]].drop_duplicates()

    # data rows: months only, build date
    if not {"series_id", "year", "period", "value"}.issubset(set(data.columns)):
        raise RuntimeError("Unexpected la.data.* columns; expected series_id, year, period, value.")

    data = data[data["period"].str.match(r"M(0[1-9]|1[0-2])")]
    data["year"]  = data["year"].astype(int)
    data["month"] = data["period"].str[-2:].astype(int)
    data["date"]  = pd.to_datetime(dict(year=data["year"], month=data["month"], day=1))
    data["unemp_rate_sa"] = pd.to_numeric(data["value"], errors="coerce")

    # keep only the target series and merge
    df = data.merge(series_keep, on="series_id", how="inner").copy()

    # derive state_fips from series_id pattern "LASST##..."
    # slice(5,7) -> the two-digit state FIPS
    df["state_fips"] = df["series_id"].str.slice(5, 7)

    # attach state names via a small static map (includes DC)
    FIPS_TO_STATE = {
        "01":"Alabama","02":"Alaska","04":"Arizona","05":"Arkansas","06":"California","08":"Colorado",
        "09":"Connecticut","10":"Delaware","11":"District of Columbia","12":"Florida","13":"Georgia",
        "15":"Hawaii","16":"Idaho","17":"Illinois","18":"Indiana","19":"Iowa","20":"Kansas","21":"Kentucky",
        "22":"Louisiana","23":"Maine","24":"Maryland","25":"Massachusetts","26":"Michigan","27":"Minnesota",
        "28":"Mississippi","29":"Missouri","30":"Montana","31":"Nebraska","32":"Nevada","33":"New Hampshire",
        "34":"New Jersey","35":"New Mexico","36":"New York","37":"North Carolina","38":"North Dakota",
        "39":"Ohio","40":"Oklahoma","41":"Oregon","42":"Pennsylvania","44":"Rhode Island","45":"South Carolina",
        "46":"South Dakota","47":"Tennessee","48":"Texas","49":"Utah","50":"Vermont","51":"Virginia","53":"Washington",
        "54":"West Virginia","55":"Wisconsin","56":"Wyoming"
    }
    df["state"] = df["state_fips"].map(FIPS_TO_STATE)

    # keep tidy columns, one row per state-month
    df = df[["state_fips", "state", "date", "unemp_rate_sa"]].drop_duplicates(["state_fips","date"])
    df = df.sort_values(["state_fips", "date"]).reset_index(drop=True)

    return df

# --- quick CLI self-test ------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data_raw")
    args = parser.parse_args()

    df = load_laus(args.data_dir)

    print(df.head(10).to_string(index=False))
    print("\nRows:", len(df))
    print("States:", df["state_fips"].nunique())
    print("Date range:", df["date"].min(), "→", df["date"].max())

    per_state = df.groupby("state_fips").size()
    print("Per-state rows — mean:", round(per_state.mean(), 1),
          "min:", int(per_state.min()), "max:", int(per_state.max()))

    missing_report = []
    for st, g in df.groupby("state_fips", sort=True):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
        missing = idx.difference(pd.DatetimeIndex(g["date"]))
        if len(missing):
            missing_report.append((st, len(missing)))
    if missing_report:
        print("\nWarning: missing months (state_fips, count):", missing_report)
    else:
        print("\nNo missing months within each state’s date span.")