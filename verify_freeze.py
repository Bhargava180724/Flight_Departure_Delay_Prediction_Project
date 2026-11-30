# Check that the frozen files match data_manifest.json (P10 'done when').

#  python verify_freeze.py            # files in the repo root
# python verify_freeze.py data       # or in another folder

# Also checks row counts, split counts, the feature whitelist and the label.
# Exits with code 1 if anything does not match.

import hashlib
import json
import os
import sys

import pandas as pd

FORBIDDEN = {"TAXI_OUT", "WHEELS_OFF", "AIR_TIME", "ELAPSED_TIME", "WHEELS_ON", "TAXI_IN",
            "DEPARTURE_TIME", "ARRIVAL_TIME", "ARRIVAL_DELAY", "CANCELLED", "DIVERTED",
            "CANCELLATION_REASON", "AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY",
            "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY", "DEPARTURE_DELAY", "LATE",
            "actual_dep_utc", "actual_arr_utc"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(root="."):
    j = lambda n: json.load(open(os.path.join(root, n)))          # noqa: E731
    manifest, spec, splits = j("data_manifest.json"), j("feature_spec.json"), j("split_manifest.json")
    ok = True

    for name, expected in manifest["sha256"].items():
        got = sha256(os.path.join(root, name))
        good = got == expected
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} sha256 {name}")
        if not good and name.endswith((".json", ".csv")):
            print("     (text file: check that Git did not convert line endings, see .gitattributes)")

    assert not FORBIDDEN & set(spec["features"]), "forbidden column in feature list"
    for tag in ["T30", "T360"]:
        name = f"features_{tag}.parquet"
        d = pd.read_parquet(os.path.join(root, name))
        checks = {
            "rows": len(d) == manifest["rows"][name],
            "split counts": d.split.value_counts().to_dict() == splits[f"counts_{tag}"],
            "test flights": int((d.split == "test").sum()) == splits["test_flights"][tag],
            "test start": str(d.loc[d.split == "test", "sched_dep_utc"].min()) == splits["test_start"],
            "features present": set(spec["features"]) <= set(d.columns),
            "LATE == delay>=15": bool((d.LATE == (d.DEPARTURE_DELAY >= 15)).all()),
            "wx_age_min >= 0": bool((d.wx_age_min.dropna() >= 0).all()),
            "T = sched - lead": bool(((d.sched_dep_utc - d["T"]) ==
                                    pd.Timedelta(minutes=spec["checkpoints_min"][tag])).all()),
        }
        for k, v in checks.items():
            ok &= v
            print(f"{'OK  ' if v else 'FAIL'} {name}: {k}")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
