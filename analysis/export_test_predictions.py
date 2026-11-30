"""Per-flight final predictions as readable CSV files: results/final/test_predictions_<ckpt>.csv.

    python analysis/export_test_predictions.py

One row per test flight (Dec 8-31): the flight, the true label, and one column per model with the probability of
LATE averaged over the 3 seeds. It only READS the saved predictions in results/final/preds/ and the test rows;
it does not train or score anything, so it cannot change the final results.
"""
import glob
import os

from common import ROOT, checkpoints, load, np, pd

FINAL = os.path.join(ROOT, "results", "final")
KEEP = ["sched_dep_utc", "AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "LATE"]


def main():
    for ck in checkpoints():
        d = load(ck, final=True)
        t = d[d.split == "test"].reset_index(drop=True)
        out = t[KEEP].rename(columns={"LATE": "actual_late"}).copy()
        models = sorted({os.path.basename(f).split("_", 1)[1].rsplit("_", 1)[0] for f in glob.glob(os.path.join(FINAL, "preds", f"{ck}_*.npy"))})
        for m in models:
            p = np.mean([np.load(f) for f in sorted(glob.glob(os.path.join(FINAL, "preds", f"{ck}_{m}_*.npy")))], axis=0)
            assert len(p) == len(out), (ck, m)
            out[f"p_late_{m}"] = p.round(5)
        path = os.path.join(FINAL, f"test_predictions_{ck}.csv")
        out.to_csv(path, index=False)
        print(ck, len(out), "flights,", len(models), "models ->", os.path.relpath(path, ROOT), f"({os.path.getsize(path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
