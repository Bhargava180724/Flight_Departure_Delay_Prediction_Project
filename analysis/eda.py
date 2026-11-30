"""Step 6: exploratory data analysis from development data only -> results/eda/.

    python analysis/eda.py

Charts and CSV tables:
  late_rate_by_group.png (+ csv)   LATE rate by month, day of week, hour, airline, origin airport
  delay_distribution.png           departure delay in minutes with the 15-minute line
  missing_values.png (+ csv)       share missing per feature, both checkpoints
  weather_coverage_by_airport.png  share of flights with weather at T and weather age, per origin
  late_rate_vs_weather.png         LATE rate against visibility, wind, gust, precipitation
  late_rate_vs_prev_delay.png      LATE rate against previous-leg arrival delay (T30)
"""
import os

from common import (ROOT, load, np, out_dir, pd, plt, savefig)

OUT = out_dir("eda")


def rate_table(d, col):
    g = d.groupby(col, observed=True).LATE.agg(["mean", "size"]).rename(columns={"mean": "late_rate", "size": "flights"})
    g.index.name = "value"
    g.insert(0, "group", col)
    return g.reset_index()


def binned_rate(d, col, q=10, min_n=500, edges=None):
    s = d[col]
    ok = s.notna()
    bins = pd.cut(s[ok], edges, include_lowest=True) if edges else pd.qcut(s[ok], q=q, duplicates="drop")
    g = d.loc[ok].groupby(bins, observed=True).LATE.agg(["mean", "size"])
    g = g[g["size"] >= min_n]
    return [iv.mid for iv in g.index], g["mean"].to_numpy()


def main():
    d30 = load("T30", extra_cols=("DEPARTURE_DELAY",))
    d360 = load("T360")
    base = d30.LATE.mean()
    print(f"T30 development flights: {len(d30):,}  LATE rate {base:.4f}")

    groups = ["MONTH", "dow", "dep_hour", "AIRLINE", "ORIGIN_AIRPORT"]
    tabs = pd.concat([rate_table(d30, c) for c in groups], ignore_index=True)
    tabs.to_csv(os.path.join(OUT, "late_rate_by_group.csv"), index=False)
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for ax, c in zip(axes.ravel(), groups):
        t = tabs[tabs.group == c]
        if c in ("AIRLINE", "ORIGIN_AIRPORT"):
            t = t.sort_values("late_rate", ascending=False)
        ax.bar(t.value.astype(str), t.late_rate, color="#4c78a8")
        ax.axhline(base, color="red", ls="--", lw=1, label=f"overall {base:.3f}")
        ax.set_title(f"LATE rate by {c}")
        ax.set_ylabel("LATE rate")
        ax.tick_params(axis="x", rotation=90 if len(t) > 12 else 0, labelsize=8)
        ax.legend(fontsize=8)
    axes.ravel()[-1].axis("off")
    savefig(fig, os.path.join(OUT, "late_rate_by_group.png"))

    delay = d30.DEPARTURE_DELAY.clip(-60, 240)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(delay, bins=150, color="#4c78a8")
    ax.axvline(15, color="red", ls="--", label="15 min (LATE threshold)")
    ax.set_yscale("log")
    ax.set_xlabel("departure delay (min, clipped to -60..240)")
    ax.set_ylabel("flights (log scale)")
    ax.set_title(f"Departure delay distribution (median {d30.DEPARTURE_DELAY.median():.0f} min, "
                 f"{base:.1%} late)")
    ax.legend()
    savefig(fig, os.path.join(OUT, "delay_distribution.png"))

    feats = [c for c in d30.columns if c in d360.columns and c not in ("LATE", "split", "sched_dep_utc", "DEPARTURE_DELAY")]
    miss = pd.DataFrame({"T30": d30[feats].isna().mean(), "T360": d360[feats].isna().mean()}).sort_values("T30", ascending=False)
    miss.index.name = "feature"
    miss.to_csv(os.path.join(OUT, "missing_values.csv"))
    fig, ax = plt.subplots(figsize=(10, 6))
    miss.plot.barh(ax=ax, color=["#4c78a8", "#f58518"])
    ax.invert_yaxis()
    ax.set_xlabel("share of flights with the value missing")
    ax.set_title("Missing values per feature (development data)")
    savefig(fig, os.path.join(OUT, "missing_values.png"))

    cov = d30.groupby("ORIGIN_AIRPORT").agg(flights=("LATE", "size"), weather_available=("wx_tmpf", lambda s: s.notna().mean()),
                                              median_weather_age_min=("wx_age_min", "median")).sort_values("weather_available")
    cov.to_csv(os.path.join(OUT, "weather_coverage_by_airport.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].barh(cov.index.astype(str), cov.weather_available, color="#4c78a8")
    axes[0].set_xlabel("share of flights with weather at T")
    axes[0].set_title("Weather coverage by origin airport")
    axes[1].barh(cov.index.astype(str), cov.median_weather_age_min, color="#f58518")
    axes[1].set_xlabel("median age of the weather observation (min)")
    axes[1].set_title("Weather age by origin airport")
    for a in axes:
        a.tick_params(axis="y", labelsize=8)
    savefig(fig, os.path.join(OUT, "weather_coverage_by_airport.png"))

    wx = [("wx_vsby", "visibility (miles)", [0, 1, 2, 3, 5, 7, 9, 10, 100]), ("wx_sknt", "wind speed (knots)", None),
          ("wx_gust", "gust (knots)", None), ("wx_p01i", "precipitation last hour (in)", [-1, 0, 0.01, 0.05, 0.1, 0.25, 100])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (c, label, edges) in zip(axes.ravel(), wx):
        x, r = binned_rate(d30, c, edges=edges)
        ax.plot(x, r, marker="o")
        ax.axhline(base, color="red", ls="--", lw=1)
        ax.set_xlabel(label + (" (bin mid-points)" if edges else " (decile mid-points)"))
        ax.set_ylabel("LATE rate")
        ax.set_title(f"LATE rate vs {c} (missing {d30[c].isna().mean():.0%})")
    savefig(fig, os.path.join(OUT, "late_rate_vs_weather.png"))

    s = d30.prev_arr_delay_T
    bins = [-np.inf, -30, -15, -5, 0, 5, 15, 30, 60, 120, np.inf]
    b = pd.cut(s, bins)
    tab = d30.groupby(b, observed=True).LATE.agg(["mean", "size"])
    tab.index = tab.index.astype(str)
    tab.loc["previous leg not landed by T"] = [d30.loc[s.isna(), "LATE"].mean(), int(s.isna().sum())]
    tab.rename(columns={"mean": "late_rate", "size": "flights"}).to_csv(os.path.join(OUT, "late_rate_vs_prev_delay.csv"))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(tab.index, tab["mean"], color="#4c78a8")
    ax.axhline(base, color="red", ls="--", lw=1, label=f"overall {base:.3f}")
    ax.set_ylabel("LATE rate")
    ax.set_xlabel("arrival delay of the aircraft's previous leg at T (min)")
    ax.set_title("LATE rate vs previous-leg delay (T30)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.legend()
    savefig(fig, os.path.join(OUT, "late_rate_vs_prev_delay.png"))
    print("EDA done ->", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
