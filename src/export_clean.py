# src/export_clean.py
from pathlib import Path
from src.fetch_laus import load_laus
from src.fetch_jolts import load_jolts

def main(data_dir="data_raw", out_dir="data_out"):
    Path(out_dir).mkdir(exist_ok=True)
    laus = load_laus(data_dir)
    laus.to_csv(f"{out_dir}/laus_clean.csv", index=False)
    print("Wrote", laus.shape, "to", f"{out_dir}/laus_clean.csv")

    jolts = load_jolts(data_dir, keep_level=True)
    jolts.to_csv(f"{out_dir}/jolts_clean.csv", index=False)
    print("Wrote", jolts.shape, "to", f"{out_dir}/jolts_clean.csv")

if __name__ == "__main__":
    main()