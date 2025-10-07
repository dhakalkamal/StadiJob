from pathlib import Path
import pandas as pd

# ---------- tiny delimiter sniffer ----------
def _read_any(path):
    path = Path(path)
    with path.open("r", errors="ignore") as f:
        first = f.readline()
    if "|" in first: sep = "|"
    elif "\t" in first: sep = "\t"
    elif "," in first: sep = ","
    else: sep = None
    if sep:
        return pd.read_csv(path, sep=sep, dtype=str)
    return pd.read_csv(path, delim_whitespace=True, dtype=str, engine="python")

def _pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

FIPS_TO_STATE = {
    "01":"Alabama","02":"Alaska","04":"Arizona","05":"Arkansas","06":"California","08":"Colorado","09":"Connecticut",
    "10":"Delaware","11":"District of Columbia","12":"Florida","13":"Georgia","15":"Hawaii","16":"Idaho","17":"Illinois",
    "18":"Indiana","19":"Iowa","20":"Kansas","21":"Kentucky","22":"Louisiana","23":"Maine","24":"Maryland","25":"Massachusetts",
    "26":"Michigan","27":"Minnesota","28":"Mississippi","29":"Missouri","30":"Montana","31":"Nebraska","32":"Nevada",
    "33":"New Hampshire","34":"New Jersey","35":"New Mexico","36":"New York","37":"North Carolina","38":"North Dakota",
    "39":"Ohio","40":"Oklahoma","41":"Oregon","42":"Pennsylvania","44":"Rhode Island","45":"South Carolina","46":"South Dakota",
    "47":"Tennessee","48":"Texas","49":"Utah","50":"Vermont","51":"Virginia","53":"Washington","54":"West Virginia",
    "55":"Wisconsin","56":"Wyoming"
}

def _is_total_nonfarm(series, ind_col):
    """Return a boolean mask for 'total nonfarm' across variant industry codes (00, 000, 00000000, etc.)."""
    if ind_col not in series:  # if no industry column, accept all
        return pd.Series(True, index=series.index)
    s = series[ind_col].fillna("").astype(str)
    # strip non-digits, pad left with zeros, check if all zeros
    sd = s.str.replace(r"\D", "", regex=True)
    return sd.eq("") | (sd.astype(str).str.lstrip("0").eq(""))

def load_jolts(data_dir="data_raw", keep_level=False, debug=False):
    """
    Returns monthly state JOLTS Job Openings Rate (JOR) (and optionally LEVEL).
    Columns: state_fips, state, date, jor [, jol]
    """
    data_dir = Path(data_dir)
    series = _read_any(data_dir / "jt.series")
    data   = _read_any(data_dir / "jt.data.0.Current")

    # normalize columns
    for df in (series, data):
        df.columns = df.columns.str.strip().str.lower()

    de_col   = _pick(series, ["dataelement_code","data_element_code","dataelement"])
    rate_col = _pick(series, ["ratelevel_code","rate_level_code","ratelevel"])
    seas_col = _pick(series, ["seasonal"])
    ind_col  = _pick(series, ["industry_code","industry"])
    st_col   = _pick(series, ["state_code","state"])

    ser = series.copy()

    # --- Select "Job Openings Rate" ---
    # Path A: explicit 'JOR' code present
    if de_col and ser[de_col].str.upper().eq("JOR").any():
        mask = ser[de_col].str.upper().eq("JOR")
    else:
        # Path B: JO + ratelevel R
        if not de_col or not rate_col:
            raise RuntimeError("JOLTS series missing dataelement_code/ratelevel_code; can't identify Job Openings Rate")
        mask = ser[de_col].str.upper().eq("JO") & ser[rate_col].str.upper().eq("R")
    ser = ser[mask]

    # Seasonally adjusted if available
    if seas_col in ser.columns:
        ser = ser[ser[seas_col].str.upper().eq("S")]

    # Keep total nonfarm only (industry all zeros) if industry column exists
    ser = ser[_is_total_nonfarm(ser, ind_col)]

    # Derive state_fips (prefer explicit state_code; else parse from series_id pattern ST##)
    if st_col in ser.columns:
        ser["state_fips"] = ser[st_col].astype(str).str.zfill(2)
    else:
        ser["state_fips"] = ser["series_id"].str.extract(r"ST(\d{2})", expand=False)

    ser = ser[ser["state_fips"].str.match(r"^\d{2}$", na=False)].copy()
    ser["state"] = ser["state_fips"].map(FIPS_TO_STATE)
    ser = ser[ser["state"].notna()]  # drop territories not in the map
    ser = ser[["series_id","state_fips","state"]].drop_duplicates()

    # --- Observations ---
    need = {"series_id","year","period","value"}
    if not need.issubset(data.columns):
        raise RuntimeError(f"Unexpected jt.data.* columns: have {sorted(data.columns)}; need {sorted(need)}")

    obs = data[data["period"].str.match(r"M(0[1-9]|1[0-2])", na=False)].copy()
    obs["year"]  = pd.to_numeric(obs["year"], errors="coerce").astype("Int64")
    obs["month"] = obs["period"].str[-2:].astype(int)
    obs["date"]  = pd.to_datetime(dict(year=obs["year"].astype(int), month=obs["month"], day=1), errors="coerce")
    obs["jor"]   = pd.to_numeric(obs["value"], errors="coerce")

    df = obs.merge(ser, on="series_id", how="inner")
    df = df[["state_fips","state","date","jor"]].dropna(subset=["state_fips","date"])
    df["state_fips"] = df["state_fips"].astype(str).str.zfill(2)
    df = df.drop_duplicates(["state_fips","date"]).sort_values(["state_fips","date"]).reset_index(drop=True)

    # --- Optional LEVEL (Job Openings Level) ---
    if keep_level:
        serL = series.copy()
        # Path A: explicit 'JOL'
        if de_col and serL[de_col].str.upper().eq("JOL").any():
            maskL = serL[de_col].str.upper().eq("JOL")
        else:
            # Path B: JO + ratelevel L
            if not de_col or not rate_col:
                raise RuntimeError("Missing columns to derive Job Openings Level")
            maskL = serL[de_col].str.upper().eq("JO") & serL[rate_col].str.upper().eq("L")
        serL = serL[maskL]
        if seas_col in serL.columns:
            serL = serL[serL[seas_col].str.upper().eq("S")]
        serL = serL[_is_total_nonfarm(serL, ind_col)]
        if st_col in serL.columns:
            serL["state_fips"] = serL[st_col].astype(str).str.zfill(2)
        else:
            serL["state_fips"] = serL["series_id"].str.extract(r"ST(\d{2})", expand=False)
        serL = serL[serL["state_fips"].str.match(r"^\d{2}$", na=False)][["series_id","state_fips"]].drop_duplicates()

        obsL = obs.copy()
        obsL["jol"] = pd.to_numeric(obsL["jor"], errors="coerce")  # will be replaced by merging correct series
        jol = data[data["period"].str.match(r"M(0[1-9]|1[0-2])", na=False)].copy()
        jol["year"]  = pd.to_numeric(jol["year"], errors="coerce").astype("Int64")
        jol["month"] = jol["period"].str[-2:].astype(int)
        jol["date"]  = pd.to_datetime(dict(year=jol["year"].astype(int), month=jol["month"], day=1), errors="coerce")
        jol["jol"]   = pd.to_numeric(jol["value"], errors="coerce")
        jol = jol.merge(serL, on="series_id", how="inner")
        jol = jol[["state_fips","date","jol"]].drop_duplicates(["state_fips","date"])
        df = df.merge(jol, on=["state_fips","date"], how="left")

    if debug:
        print("DEBUG: uniques in dataelement_code:", [] if de_col is None else sorted(series[de_col].dropna().str.upper().unique().tolist()))
        print("DEBUG: uniques in ratelevel_code:", [] if rate_col is None else sorted(series[rate_col].dropna().str.upper().unique().tolist()))
        print("DEBUG: series total:", len(series))
        print("DEBUG: selected JO-rate series:", len(ser))
        print("DEBUG: obs monthly rows:", len(obs))
        print("DEBUG: merged rows:", len(df))

    return df

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data_raw")
    p.add_argument("--keep_level", action="store_true")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    df = load_jolts(args.data_dir, keep_level=args.keep_level, debug=args.debug)
    if len(df) == 0:
        print("Empty result — verify your raw files and run with --debug for diagnostics.")
    else:
        print(df.head(10).to_string(index=False))
        print("\nRows:", len(df))
        print("States:", df["state_fips"].nunique())
        print("Date range:", df["date"].min(), "→", df["date"].max())