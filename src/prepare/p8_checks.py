# P8 - leakage tests and sanity checks. Every check raises AssertionError on failure.
# Returns a dict of results that run_prepare.py saves to results/p8_checks.json.

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from . import config as C
# each has < 255 levels (HGB limit)
HGB_CAT = ["AIRLINE", "ORIGIN_AIRPORT", "wx_skyc1"]

def to_X(d, features=C.FEATURES, categorical=C.CATEGORICAL):
    # Numeric matrix for the quick checks (categoricals -> integer codes).
    X = d[features].copy()
    for c in categorical:
        X[c] = pd.factorize(X[c].astype(str))[0]
    return X.astype("float32")


def check_airport_load(df, d30, n=200, seed=42, W=C.LOAD_WINDOW_MIN):
    # 1) Recompute the airport-load features by brute force and compare.
    rng = np.random.RandomState(seed)
    ops = df.loc[df.actual_dep_utc.notna(), ["ORIGIN_AIRPORT", "actual_dep_utc", "DEPARTURE_DELAY"]]
    ops_by = {str(k): g for k, g in ops.groupby("ORIGIN_AIRPORT")}
    for i in rng.choice(len(d30), n, replace=False):
        r = d30.iloc[i]
        g = ops_by[str(r.ORIGIN_AIRPORT)]
        pool = g[(g.actual_dep_utc <= r["T"]) & (g.actual_dep_utc > r["T"] - pd.Timedelta(minutes=W))]
        assert len(pool) == int(r.origin_dep_cnt_120), ("count", i)
        if len(pool):
            assert abs((pool.DEPARTURE_DELAY >= 15).mean() - r.origin_late_rate_120) < 1e-9, ("late", i)
            assert abs(pool.DEPARTURE_DELAY.mean() - r.origin_mean_delay_120) < 1e-9, ("mean", i)
        else:
            assert np.isnan(r.origin_late_rate_120)
    print(f"1) airport-load brute-force check: PASS ({n} flights)")
    return {"passed": True, "flights_checked": n}


def check_prev_leg(df, d, tag, n=400, seed=1):
    # 2) Previous-leg features, checked against the FULL table (incl. cancelled).
    s = d.sample(n, random_state=seed)
    sub = df[df.TAIL_NUMBER.isin(s.TAIL_NUMBER.dropna().unique())]
    by_tail = {k: g.sort_values("sched_dep_utc") for k, g in sub.groupby("TAIL_NUMBER")}
    checked = 0
    for _, r in s.iterrows():
        if pd.isna(r.TAIL_NUMBER):
            continue
        g = by_tail[r.TAIL_NUMBER]
        if (g.sched_dep_utc == r.sched_dep_utc).sum() > 1:
            # ties: skip
            continue
        prev = g[g.sched_dep_utc < r.sched_dep_utc]
        if prev.empty:
            assert r.prev_landed_by_T == 0
            continue
        p = prev.iloc[-1]
        if (prev.sched_dep_utc == p.sched_dep_utc).sum() > 1:
            continue
        landed = pd.notna(p.actual_arr_utc) and p.actual_arr_utc <= r["T"]
        assert bool(r.prev_landed_by_T) == bool(landed), (tag, "landed flag")
        if landed:
            assert r.prev_arr_delay_T == p.ARRIVAL_DELAY, (tag, "delay value")
        else:
            assert pd.isna(r.prev_arr_delay_T), (tag, "value without landing")
        checked += 1
    assert d.loc[d.prev_arr_delay_T.notna(), "prev_landed_by_T"].eq(1).all()
    print(f"2) prev-leg check {tag}: PASS ({checked} flights compared)")
    return {"passed": True, "flights_compared": checked}


def single_feature_screen(d30, n=300_000, seed=0, flag=0.8):
    # 5) Depth-4 tree per feature, in-sample ROC-AUC. Above ~0.8 => investigate.
    dev = d30[d30.split == "dev"].sample(n, random_state=seed)
    Xs, ys = to_X(dev).fillna(-999), dev.LATE.values
    out = {}
    print("5) single-feature screen (depth-4 tree, in-sample AUC):")
    for f in C.FEATURES:
        t = DecisionTreeClassifier(max_depth=4, random_state=0).fit(Xs[[f]], ys)
        auc = float(roc_auc_score(ys, t.predict_proba(Xs[[f]])[:, 1]))
        out[f] = round(auc, 4)
        print(f"   {f:24s} {auc:.3f}{'   <-- CHECK' if auc > flag else ''}")
    return out


def checkpoint_expectation(d30, d360, n_train=500_000, seed=0):
    # 6) T-30 should beat T-360 on the November fold.
    nov_a, nov_b = C.FOLDS[11]
    res = {}
    for tag, d in [("T30", d30), ("T360", d360)]:
        dv = d[d.split == "dev"]
        tr = dv[dv.sched_dep_utc < nov_a - C.GAP].sample(n_train, random_state=seed)
        va = dv[(dv.sched_dep_utc >= nov_a) & (dv.sched_dep_utc < nov_b)]
        m = HistGradientBoostingClassifier(
            max_iter=150, random_state=0,
            categorical_features=[f in HGB_CAT for f in C.FEATURES])
        m.fit(to_X(tr), tr.LATE)
        res[tag] = float(roc_auc_score(va.LATE, m.predict_proba(to_X(va))[:, 1]))
    print("6) Nov-fold ROC-AUC:", {k: round(v, 4) for k, v in res.items()})
    assert res["T30"] > res["T360"], "T-30 should score higher than T-360"
    print("   T-30 > T-360: PASS")
    return res

def run_all(df, d30, d360):
    results = {"cancelled_with_departure_time":
            int(((df.CANCELLED == 1) & df.actual_dep_utc.notna()).sum())}
    results["1_airport_load"] = check_airport_load(df, d30)
    results["2_prev_leg"] = {tag: check_prev_leg(df, d, tag) for tag, d in [("T30", d30), ("T360", d360)]}

    for d in (d30, d360):
        assert (d.wx_age_min.dropna() >= 0).all()
    print("3) wx_age_min >= 0: PASS")
    results["3_wx_age_nonnegative"] = True

    assert not set(C.FORBIDDEN) & set(C.FEATURES)
    assert all(f in d30.columns and f in d360.columns for f in C.FEATURES)
    print("4) forbidden-column assertion: PASS")
    results["4_no_forbidden_inputs"] = True

    results["5_single_feature_auc_T30"] = single_feature_screen(d30)
    results["6_nov_fold_auc"] = checkpoint_expectation(d30, d360)
    return results
