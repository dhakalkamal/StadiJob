# src/fetch_claims_fred.py
from __future__ import annotations
from pathlib import Path
import requests, pandas as pd
from typing import Dict, List, Tuple
from dotenv import load_dotenv, find_dotenv


# Load variables from .env if present (searched upward from cwd)
load_dotenv(find_dotenv())

FRED_API_KEY = os.getenv("FRED_API_KEY")  

# Two-digit FIPS -> USPS postal (exclude Puerto Rico to avoid 400 on PRICLAIMS)
FIPS2POSTAL: Dict[str, str] = {
    "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL","13":"GA",
    "15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA",
    "26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY",
    "37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX",
    "49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"  # no "72":"PR"
}
POSTAL2STATE = {
    "AL":"Alabama","AK":"Alaska","AZ":"Arizona","AR":"Arkansas","CA":"California","CO":"Colorado","CT":"Connecticut",
    "DE":"Delaware","DC":"District of Columbia","FL":"Florida","GA":"Georgia","HI":"Hawaii","ID":"Idaho","IL":"Illinois",
    "IN":"Indiana","IA":"Iowa","KS":"Kansas","KY":"Kentucky","LA":"Louisiana","ME":"Maine","MD":"Maryland",
    "MA":"Massachusetts","MI":"Michigan","MN":"Minnesota","MS":"Mississippi","MO":"Missouri","MT":"Montana",
    "NE":"Nebraska","NV":"Nevada","NH":"New Hampshire","NJ":"New Jersey","NM":"New Mexico","NY":"New York",
    "NC":"North Carolina","ND":"North Dakota","OH":"Ohio","OK":"Oklahoma","OR":"Oregon","PA":"Pennsylvania",
    "RI":"Rhode Island","SC":"South Carolina","SD":"South Dakota","TN":"Tennessee","TX":"Texas","UT":"Utah",
    "VT":"Vermont","VA":"Virginia","WA":"Washington","WV":"West Virginia","WI":"Wisconsin","WY":"Wyoming"
}

def _fred_obs(series_id: str, api_key: str, start="1986-01-01") -> pd.DataFrame:
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start,
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    obs = pd.DataFrame(js.get("observations", []))
    if obs.empty:
        return pd.DataFrame(columns=["date","value"])
    # FRED uses "." for missing
    obs["date"] = pd.to_datetime(obs["date"])
    obs["value"] = pd.to_numeric(obs["value"].replace(".", None), errors="coerce")
    return obs[["date","value"]]

def _weekly_to_monthly_sum(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    g = (
        df.assign(month=df["date"].dt.to_period("M"))
          .groupby("month", as_index=False)["value"].sum()
    )
    # Convert Period[M] -> month-start Timestamp
    g["date"] = g["month"].dt.to_timestamp(how="start")
    return g.rename(columns={"value": "claims"})[["date", "claims"]]

def load_claims_monthly(api_key: str = FRED_API_KEY, start="1986-01-01", verbose: bool = True) -> pd.DataFrame:
    """
    Pull weekly NSA 'Initial Claims in {STATE}' for each state (series like NYICLAIMS),
    aggregate to monthly (sum of weekly values).
    Returns: columns [state_fips, state, date, claims]
    """
    rows: List[pd.DataFrame] = []
    missing: List[Tuple[str, str, str]] = []  # (abbr, series_id, reason)

    for fips, abbr in FIPS2POSTAL.items():
        sid = f"{abbr}ICLAIMS"  # e.g., NYICLAIMS
        try:
            obs = _fred_obs(sid, api_key, start=start)
        except requests.HTTPError as e:
            reason = f"HTTP {e.response.status_code}" if e.response is not None else "HTTPError"
            missing.append((abbr, sid, reason))
            continue
        except Exception as e:
            missing.append((abbr, sid, type(e).__name__))
            continue
        m = _weekly_to_monthly_sum(obs)
        if m.empty:
            missing.append((abbr, sid, "no data"))
            continue
        m["state_fips"] = fips
        m["state"] = POSTAL2STATE[abbr]
        rows.append(m[["state_fips","state","date","claims"]])

    if not rows:
        if verbose:
            print("No states fetched. Check your API key or network.")
        return pd.DataFrame(columns=["state_fips","state","date","claims"])

    out = pd.concat(rows, ignore_index=True)
    out = out.dropna(subset=["claims"]).drop_duplicates(["state_fips","date"]).sort_values(["state_fips","date"])
    if verbose and missing:
        print("Skipped series:", missing)
        print(f"Fetched {out['state_fips'].nunique()} states; rows: {len(out)}")
    return out

if __name__ == "__main__":
    import argparse, pathlib, sys
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2000-01-01")
    p.add_argument("--out", default="data_out/claims_monthly.csv")
    p.add_argument("--api_key", default=None, help="Optional override; otherwise uses FRED_API_KEY constant.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    api_key = args.api_key or FRED_API_KEY
    if not api_key or api_key.startswith("PASTE_"):
        sys.exit("Set your FRED API key in the file or pass --api_key REAL_KEY")

    pathlib.Path("data_out").mkdir(exist_ok=True)
    df = load_claims_monthly(api_key=api_key, start=args.start, verbose=(not args.quiet))
    df.to_csv(args.out, index=False)
    print("Wrote", df.shape, "to", args.out)