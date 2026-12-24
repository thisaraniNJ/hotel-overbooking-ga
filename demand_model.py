"""
Step 3 - Demand forecast (CM4607 Part A).

Question this model answers:
    "Standing on decision date T, how many NEW bookings will still arrive
     for each of the next 14 arrival dates?"

For an arrival date that is k days after T, the new bookings are the ones
with lead time < k (they are made after T).

Three forecasts were compared on 2017 (methods 2 and 3 retrained every
month, like the cancellation model; method 1 uses 2015-2016 only):
  1. Seasonal average for the same weekday, month and k (2015-2016)
  2. Poisson gradient boosting (ML) with weekday, month, k, rooms held,
     and the recent level
  3. Recent level x weekday factor: the average for the same k over the
     last 28 days, scaled by a weekday factor from the last 26 weeks
Method 3 was the most accurate, because booking levels drifted down in 2017
and the ML model kept over-predicting. So the simulator uses method 3.

It also provides the "booking pool" the simulator samples new requests from:
real short-lead bookings (stay length, nightly rate, lead time and whether
they were later lost), plus when lost bookings free their rooms.

Note: the data holds only bookings the hotel ACCEPTED, so this is a
lower-bound estimate of true demand (requests the hotel refused are unseen).

Run:  python demand_model.py   -> results/demand_model_metrics.csv + fig_demand_forecast.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

import data_prep as dp

RESULTS = Path(__file__).parent / "results"
TEST_START = pd.Timestamp("2017-01-01")
RECENT_DAYS = 28        # window for the recent level
FACTOR_WEEKS = 26       # window for the weekday factor
ML_FEATURES = ["weekday", "month", "k", "held_k", "recent_k"]


def _cancel_days_before(df):
    """Days before arrival that a lost booking freed its room (no-show = 0)."""
    db = (df["arrival_date"] - df["cancel_date"]).dt.days
    return db.where(df["outcome"] == "cancelled", 0).where(df["outcome"] != "stayed")


def build_demand_table(df, horizon=dp.HORIZON):
    """One row per (arrival date, k = days ahead): target y and features."""
    d = df[["arrival_date", "lead_time"]].copy()
    d["db"] = _cancel_days_before(df)
    parts = []
    for k in range(1, horizon + 1):
        new = d["lead_time"] < k                               # made after T = a - k
        held = (~new) & (d["db"].isna() | (d["db"] < k))       # held at T, not cancelled by T
        g = pd.DataFrame({"arrival_date": d["arrival_date"], "y": new.astype(int),
                          "held_k": held.astype(int)}).groupby("arrival_date").sum()
        g = g.asfreq("D", fill_value=0)
        # recent level: mean y (same k) over the 28 arrival dates ending the day before T
        g["recent_k"] = g["y"].shift(k + 1).rolling(RECENT_DAYS, min_periods=14).mean()
        g["k"] = k
        parts.append(g.reset_index())
    t = pd.concat(parts, ignore_index=True)
    t["weekday"] = t["arrival_date"].dt.dayofweek
    t["month"] = t["arrival_date"].dt.month
    t["T"] = t["arrival_date"] - pd.to_timedelta(t["k"], unit="D")
    return t


def weekday_factors(table, cutoff):
    """How much busier each arrival weekday is than the recent level (last 26 weeks)."""
    rec = table[(table["arrival_date"] < cutoff)
                & (table["arrival_date"] >= cutoff - pd.Timedelta(weeks=FACTOR_WEEKS))
                & table["recent_k"].notna()]
    f = rec.groupby("weekday")["y"].sum() / rec.groupby("weekday")["recent_k"].sum()
    return f.reindex(range(7)).fillna(1.0)


class DemandModel:
    """Recent level x weekday factor (the most accurate method in the comparison)."""

    def fit(self, df, cutoff):
        cutoff = pd.Timestamp(cutoff)
        self.cutoff = cutoff
        self.table = build_demand_table(df[df["arrival_date"] < cutoff])
        self.factors = weekday_factors(self.table, cutoff)
        self.pool = booking_pool(df, cutoff)
        self.cancel_pmf = cancel_timing_pmf(df, cutoff)
        return self

    def predict_for_date(self, df, T, horizon=dp.HORIZON):
        """Expected new bookings for arrivals T+1 ... T+horizon (array of length horizon)."""
        T = pd.Timestamp(T)
        past = df[(df["arrival_date"] >= T - pd.Timedelta(days=RECENT_DAYS))
                  & (df["arrival_date"] < T)]
        lam = np.empty(horizon)
        for k in range(1, horizon + 1):
            recent_k = (past["lead_time"] < k).sum() / RECENT_DAYS
            weekday = (T + pd.Timedelta(days=k)).dayofweek
            lam[k - 1] = recent_k * self.factors[weekday]
        return lam


def booking_pool(df, cutoff, horizon=dp.HORIZON, days=365):
    """Real short-lead bookings from the year before the cutoff (outcomes known)."""
    cutoff = pd.Timestamp(cutoff)
    p = df[(df["lead_time"] < horizon)
           & (df["arrival_date"] < cutoff)
           & (df["arrival_date"] >= cutoff - pd.Timedelta(days=days))].copy()
    p["lost"] = (p["outcome"] != "stayed").astype(int)
    p["db"] = _cancel_days_before(p).fillna(0).clip(upper=p["lead_time"]).astype(int)
    p["month"] = p["arrival_date"].dt.month
    return p[["month", "lead_time", "stay_nights", "adr", "lost", "db"]].reset_index(drop=True)


def cancel_timing_pmf(df, cutoff, horizon=dp.HORIZON, days=365):
    """P(a lost booking frees its room d days before arrival), d = 0 ... horizon-1."""
    cutoff = pd.Timestamp(cutoff)
    recent = df[(df["arrival_date"] < cutoff) & (df["arrival_date"] >= cutoff - pd.Timedelta(days=days))]
    db = _cancel_days_before(recent).dropna()
    db = db[db < horizon].astype(int)
    pmf = np.bincount(db, minlength=horizon)[:horizon].astype(float)
    return pmf / pmf.sum()


# --------------------------------------------------------------------------
# Comparison for the report
# --------------------------------------------------------------------------
def main():
    RESULTS.mkdir(exist_ok=True)
    df = dp.load_bookings()
    table = build_demand_table(df)
    test = table[(table["T"] >= TEST_START) & (table["arrival_date"] <= df["arrival_date"].max())
                 & table["recent_k"].notna()]

    # 1. seasonal average from 2015-2016
    train = table[table["arrival_date"] < TEST_START]
    seasonal = train.groupby(["weekday", "month", "k"])["y"].mean()
    p_seasonal = seasonal.reindex(pd.MultiIndex.from_frame(test[["weekday", "month", "k"]])).values
    p_seasonal = np.where(np.isnan(p_seasonal), train["y"].mean(), p_seasonal)

    # 2 and 3: retrained at the start of every 2017 month
    p_ml = pd.Series(np.nan, index=test.index)
    p_recent = pd.Series(np.nan, index=test.index)
    for month in pd.date_range(TEST_START, test["T"].max(), freq="MS"):
        part = test[(test["T"] >= month) & (test["T"] < month + pd.offsets.MonthBegin(1))]
        known = table[(table["arrival_date"] < month) & table["recent_k"].notna()]
        w = np.where(known["arrival_date"] >= month - pd.Timedelta(weeks=26), 3.0, 1.0)
        ml = HistGradientBoostingRegressor(loss="poisson", random_state=0)
        ml.fit(known[ML_FEATURES], known["y"], sample_weight=w)
        p_ml[part.index] = ml.predict(part[ML_FEATURES])
        f = weekday_factors(table, month)
        p_recent[part.index] = part["recent_k"].values * f.reindex(part["weekday"]).values

    y = test["y"].values
    rows = [("Seasonal average (weekday, month, k)", p_seasonal),
            ("Poisson gradient boosting (ML), monthly retrain", p_ml.values),
            ("Recent level x weekday factor (chosen)", p_recent.values)]
    out = pd.DataFrame([(n, mean_absolute_error(y, p), p.mean()) for n, p in rows],
                       columns=["method", "MAE", "mean_predicted"])
    out["actual_mean"] = y.mean()
    out.to_csv(RESULTS / "demand_model_metrics.csv", index=False)
    print(out.round(2).to_string(index=False))

    k14 = test[test["k"] == 14]
    print(f"New bookings in an arrival date's final 14 days (2017): {k14['y'].mean():.1f} on average")
    pool = booking_pool(df, TEST_START)
    print(f"Booking pool for the simulator: {len(pool):,} short-lead bookings, {pool['lost'].mean():.1%} lost")

    # Figure: forecast vs actual for the full 14-day window (k = 14), weekly mean (same as notebook 03)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k14 = test["k"] == 14
    weekly = pd.DataFrame({"Actual": test.loc[k14, "y"].values,
                           "Seasonal average": p_seasonal[k14.values],
                           "ML (Poisson GB)": p_ml[k14].values,
                           "Recent level x weekday": p_recent[k14].values},
                          index=test.loc[k14, "arrival_date"]).resample("W").mean()
    ax = weekly.plot(figsize=(10, 4), style=["k-", "--", "--", "-"])
    ax.set(title="New bookings in the last 14 days before arrival (2017, weekly mean)", ylabel="Bookings", xlabel="")
    plt.tight_layout()
    plt.savefig(RESULTS / "fig_demand_forecast.png", dpi=150)
    print("Saved results/demand_model_metrics.csv and results/fig_demand_forecast.png")


if __name__ == "__main__":
    main()
