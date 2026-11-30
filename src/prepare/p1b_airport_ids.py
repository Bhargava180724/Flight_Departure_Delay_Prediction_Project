import numpy as np
import pandas as pd

from . import config as C

# Offline method: match each October flight to Sep/Nov flights with the same airline,
# flight number, schedule and distance, then take a majority vote per numeric ID.

AP = ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]

def map_numeric_ids(flights, airports, key=C.ID_MATCH_KEY, min_share=C.ID_MIN_SHARE):
    # Replace numeric IDs in place. Returns (flights, id2iata, mask of rows still unmapped).
    is_num = flights.ORIGIN_AIRPORT.str.isdigit() | flights.DESTINATION_AIRPORT.str.isdigit()
    num = flights.loc[is_num, key + AP].drop_duplicates()
    ref = flights.loc[flights.MONTH.isin([9, 11]), key + AP].drop_duplicates()
    m = num.merge(ref, on=key, suffixes=("_id", "_iata"))

    votes = pd.concat([
        m[[c + "_id", c + "_iata"]].set_axis(["id", "iata"], axis=1) for c in AP])
    vc = votes.value_counts().reset_index(name="n")          # sorted, biggest first
    best = vc.drop_duplicates("id").copy()
    best["share"] = best.n / best.id.map(vc.groupby("id").n.sum())

    all_ids = pd.unique(flights.loc[is_num, AP].values.ravel())
    print("distinct numeric IDs:", len(all_ids), "| IDs with a vote:", len(best))
    print("IATA codes claimed by more than one ID:", int(best.iata.duplicated().sum()))
    print("lowest-confidence mappings:")
    print(best.sort_values("share").head(10).to_string(index=False))

    best = best[best.share >= min_share]
    id2iata = dict(zip(best.id, best.iata))
    for c in AP:
        mask = flights[c].str.isdigit()
        flights.loc[mask, c] = flights.loc[mask, c].map(id2iata).fillna(flights.loc[mask, c])

    # checks
    iata = set(airports.IATA_CODE)
    bad = ~flights.ORIGIN_AIRPORT.isin(iata) | ~flights.DESTINATION_AIRPORT.isin(iata)
    n_bad = int(bad.sum())
    print("rows still unmapped:", n_bad)

    # October routes must exist with the same distance in other months
    pairs = set(map(tuple, flights.loc[flights.MONTH != 10, AP + ["DISTANCE"]]
                    .drop_duplicates().values))
    octo = flights.loc[(flights.MONTH == 10) & ~bad, AP + ["DISTANCE"]]
    ok = [t in pairs for t in map(tuple, octo.values)]
    print("October rows whose route+distance exists in other months:", round(float(np.mean(ok)), 4))

    # October volume per airport should look like September's
    cmp = pd.DataFrame({
        "sep": flights.loc[flights.MONTH == 9].ORIGIN_AIRPORT.value_counts(),
        "oct": flights.loc[flights.MONTH == 10].ORIGIN_AIRPORT.value_counts()})
    print(cmp.sort_values("sep", ascending=False).head(15))
    return flights, id2iata, bad


def choose_subset(flights, bad, top_n=C.TOP_N):
    # Top-N origin airports by flight count, October included. This is the final subset.
    top_origins = flights.loc[~bad].ORIGIN_AIRPORT.value_counts().head(top_n)
    print(top_origins)
    print("subset share of all flights:", round(top_origins.sum() / len(flights), 3))
    return top_origins.index.tolist()
