import json
import os

import pandas as pd

from . import config as C
# Read the three Kaggle CSVs. Airport codes and tail numbers are kept as strings.
def load_raw(raw_dir=C.RAW_DIR):
    flights = pd.read_csv(
        os.path.join(raw_dir, "flights.csv"),
        dtype={"AIRLINE": "string", "TAIL_NUMBER": "string",
            "ORIGIN_AIRPORT": "string", "DESTINATION_AIRPORT": "string"},
    )
    airports = pd.read_csv(os.path.join(raw_dir, "airports.csv"))
    airlines = pd.read_csv(os.path.join(raw_dir, "airlines.csv"))
    print("flights:", len(flights), "| airports:", len(airports),
        "| tail numbers:", flights.TAIL_NUMBER.nunique())
    return flights, airports, airlines


def profile(flights, airports, out_dir=C.OUT_DIR, top_n=C.TOP_N):
    # Monthly profile, base rate, numeric-ID problem, provisional top-N origins.

    # Writes profile.json. The subset is recomputed in P1b after the October IDs are
    # mapped; that later list is the one actually used.
    
    prof = flights.groupby("MONTH").agg(
        rows=("YEAR", "size"),
        cancelled=("CANCELLED", "mean"),
        diverted=("DIVERTED", "mean"),
        late=("DEPARTURE_DELAY", lambda s: (s >= 15).sum() / s.notna().sum()),
    )
    print(prof.round(4))

    op = flights[(flights.CANCELLED == 0) & flights.DEPARTURE_DELAY.notna()]
    late_rate = float((op.DEPARTURE_DELAY >= 15).mean())
    print("overall LATE rate:", round(late_rate, 4))
    print("dep-delay percentiles:",
        op.DEPARTURE_DELAY.quantile([.5, .75, .9, .99]).round(1).to_dict())
    print("missing TAIL_NUMBER:", round(flights.TAIL_NUMBER.isna().mean(), 4))

    # numeric airport-ID problem
    iata = set(airports.IATA_CODE)
    bad_org = ~flights.ORIGIN_AIRPORT.isin(iata)
    bad_dst = ~flights.DESTINATION_AIRPORT.isin(iata)
    print("rows with ORIGIN not in airports.csv :", int(bad_org.sum()))
    print("rows with DEST   not in airports.csv :", int(bad_dst.sum()))
    print("unmapped ORIGIN rows by month:")
    print(flights.loc[bad_org, "MONTH"].value_counts().sort_index())

    top_origins = flights.loc[~bad_org].ORIGIN_AIRPORT.value_counts().head(top_n)
    print(top_origins)
    subset = top_origins.index.tolist()
    print("subset share of all flights:", round(top_origins.sum() / len(flights), 3))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "profile.json"), "w") as f:
        json.dump({"rows": len(flights), "late_rate": late_rate,
                "unmapped_rows": int((bad_org | bad_dst).sum()),
                "top_origins": subset}, f, indent=2)
    return subset
