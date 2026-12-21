"""
Step 2 - Cancellation model (CM4607 Part A).

This model guesses how likely it is that a booking we still hold on day T
gets lost (cancelled or no-show) before the guest arrives.

Why snapshots? About 41.7% of bookings cancel at some point, but most cancel
a long time before arrival. Close to arrival only a few get lost. So I take a
snapshot every week: all bookings held on that day, with label 1 if the
booking was lost later.

What I did:
  * split by time (train on the past, test on the future), not random
  * random forest, it had the best score of the three models
  * last 26 weeks get 3x weight because cancellations went down over time
  * Platt recalibration on the last 8 weeks so the probabilities match
  * only use snapshots where we already know the result at the cutoff

Run:  python cancel_model.py   -> prints a table, saves a figure in results/
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import data_prep as dp

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
SNAPSHOT_CACHE = ROOT / "data" / "snapshots.pkl"

EXTRA_FEATURES = ["days_to_arrival", "days_held"]
MODEL_FEATURES = dp.FEATURE_COLUMNS + EXTRA_FEATURES
NUMERIC_FEATURES = [c for c in MODEL_FEATURES if c not in dp.CATEGORICAL_COLUMNS]
LABEL_DELAY = pd.Timedelta(days=dp.HORIZON + 1)  # result is only known after the last arrival
TEST_START = pd.Timestamp("2017-01-01")


# --------------------------------------------------------------------------
# Snapshots
# --------------------------------------------------------------------------
def add_snapshot_features(held, T):
    """Add the two features that depend on date T."""
    held = held.copy()
    held["T"] = pd.Timestamp(T)
    held["days_to_arrival"] = (held["arrival_date"] - held["T"]).dt.days
    held["days_held"] = (held["T"] - held["booking_date"]).dt.days
    return held


def build_snapshots(df, start="2015-07-15", end="2017-08-16", freq="7D"):
    """One row per booking held on each date T."""
    parts = []
    for T in pd.date_range(start, end, freq=freq):
        held = dp.on_the_books(df, T)
        held = held[~held["in_house"]]          # guests already in the hotel can't cancel
        parts.append(add_snapshot_features(held, T))
    snaps = pd.concat(parts, ignore_index=True)
    snaps["lost"] = (snaps["outcome"] != "stayed").astype(int)
    return snaps


def load_snapshots(df=None):
    """Build the snapshots once and save them so it is faster next time."""
    if SNAPSHOT_CACHE.exists():
        return pd.read_pickle(SNAPSHOT_CACHE)
    df = dp.load_bookings() if df is None else df
    snaps = build_snapshots(df)
    snaps.to_pickle(SNAPSHOT_CACHE)
    return snaps


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def make_model(kind="hgb"):
    """The three models used in the report."""
    if kind == "hgb":
        return HistGradientBoostingClassifier(categorical_features="from_dtype",
                                              random_state=0)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), dp.CATEGORICAL_COLUMNS),
        ("num", StandardScaler() if kind == "logreg" else "passthrough", NUMERIC_FEATURES),
    ])
    if kind == "logreg":
        return make_pipeline(pre, LogisticRegression(max_iter=2000))
    if kind == "rf":
        return make_pipeline(pre, RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                         n_jobs=-1, random_state=0))
    raise ValueError(kind)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


class CancelModel:
    """Random forest + weight on recent weeks + Platt recalibration."""

    def __init__(self, kind="rf", recency_weeks=26, recency_weight=3.0, calib_weeks=8):
        self.kind = kind
        self.recency_weeks = recency_weeks
        self.recency_weight = recency_weight
        self.calib_weeks = calib_weeks

    def fit(self, snaps, cutoff):
        """Train with only the data we had on `cutoff` (no peeking at the future)."""
        cutoff = pd.Timestamp(cutoff)
        known = snaps[snaps["T"] <= cutoff - LABEL_DELAY]
        cal_start = known["T"].max() - pd.Timedelta(weeks=self.calib_weeks)
        train = known[known["T"] <= cal_start]
        calib = known[known["T"] > cal_start]

        recent = train["T"] > train["T"].max() - pd.Timedelta(weeks=self.recency_weeks)
        weights = np.where(recent, self.recency_weight, 1.0)

        model = make_model(self.kind)
        if self.kind == "hgb":
            fit_args = {"sample_weight": weights}
        else:  # in a pipeline the weight goes to the last step
            fit_args = {f"{model.steps[-1][0]}__sample_weight": weights}
        self.model = model.fit(train[MODEL_FEATURES], train["lost"], **fit_args)
        raw = self.model.predict_proba(calib[MODEL_FEATURES])[:, 1]
        self.platt = LogisticRegression(C=1e6).fit(_logit(raw), calib["lost"])
        self.cutoff = cutoff
        return self

    def predict_raw(self, X):
        return self.model.predict_proba(X[MODEL_FEATURES])[:, 1]

    def predict(self, X):
        """Calibrated chance that each booking is lost."""
        return self.platt.predict_proba(_logit(self.predict_raw(X)))[:, 1]


def train_for_date(T, df=None, snaps=None):
    """Model we would use on date T."""
    snaps = load_snapshots(df) if snaps is None else snaps
    return CancelModel().fit(snaps, T)


# --------------------------------------------------------------------------
# Evaluation for the report
# --------------------------------------------------------------------------
def reliability(y, p, bins=10):
    """Average predicted vs real rate in equal size bins."""
    q = pd.qcut(p, bins, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin", observed=True).mean()
    return t["p"].values, t["y"].values


def main():
    import matplotlib
    matplotlib.use("Agg")                  # save figures to file, no window
    import matplotlib.pyplot as plt

    RESULTS.mkdir(exist_ok=True)
    df = dp.load_bookings()
    snaps = load_snapshots(df)
    test = snaps[snaps["T"] >= TEST_START]
    train = snaps[snaps["T"] <= TEST_START - LABEL_DELAY]
    y = test["lost"].values
    print(f"Snapshot rows: train {len(train):,}, test (2017) {len(test):,}")
    print(f"Share lost: train {train['lost'].mean():.1%}, test {y.mean():.1%}")

    rows, curves = [], {}

    # (a) booking time model, to show why snapshots are needed
    bt_train = df[df["arrival_date"] < TEST_START]
    bt = make_model("hgb").fit(bt_train[dp.FEATURE_COLUMNS], bt_train["is_canceled"])
    p = bt.predict_proba(test[dp.FEATURE_COLUMNS])[:, 1]
    rows.append(("Booking-time model (for comparison)", roc_auc_score(y, p),
                 brier_score_loss(y, p), p.mean()))

    # (b) three snapshot models, trained once on 2015-2016
    names = {"logreg": "Logistic regression", "rf": "Random forest", "hgb": "Gradient boosting"}
    for kind, name in names.items():
        m = make_model(kind).fit(train[MODEL_FEATURES], train["lost"])
        p = m.predict_proba(test[MODEL_FEATURES])[:, 1]
        rows.append((f"Snapshot: {name}", roc_auc_score(y, p), brier_score_loss(y, p), p.mean()))
        curves[name] = roc_curve(y, p)[:2]

    # (c) final way: retrain every month, weight recent weeks, recalibrate
    raw_all, cal_all, idx_all = [], [], []
    for month in pd.date_range(TEST_START, test["T"].max(), freq="MS"):
        cm = CancelModel().fit(snaps, month)
        part = test[(test["T"] >= month) & (test["T"] < month + pd.offsets.MonthBegin(1))]
        if part.empty:
            continue
        raw_all.append(cm.predict_raw(part))
        cal_all.append(cm.predict(part))
        idx_all.append(part.index)
    idx = np.concatenate(idx_all)
    y_roll = snaps.loc[idx, "lost"].values
    p_raw, p_cal = np.concatenate(raw_all), np.concatenate(cal_all)
    rows.append(("Final: monthly retrain + recency, before recalibration",
                 roc_auc_score(y_roll, p_raw), brier_score_loss(y_roll, p_raw), p_raw.mean()))
    rows.append(("Final: monthly retrain + recency + Platt recalibration",
                 roc_auc_score(y_roll, p_cal), brier_score_loss(y_roll, p_cal), p_cal.mean()))

    table = pd.DataFrame(rows, columns=["model", "AUC", "Brier", "mean_predicted"])
    table["actual_rate"] = y.mean()
    table.to_csv(RESULTS / "cancel_model_metrics.csv", index=False)
    with pd.option_context("display.width", 140):
        print(table.round(3).to_string(index=False))

    # Figure: ROC and reliability
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, (fpr, tpr) in curves.items():
        ax[0].plot(fpr, tpr, label=name)
    fpr, tpr = roc_curve(y_roll, p_cal)[:2]
    ax[0].plot(fpr, tpr, label="Final (monthly, calibrated)", lw=2.2)
    ax[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate",
              title="ROC curves on 2017 decision dates")
    ax[0].legend(fontsize=8)
    for p_, lab in ((p_raw, "Before recalibration"), (p_cal, "After recalibration")):
        mp, obs = reliability(y_roll, p_)
        ax[1].plot(mp, obs, marker="o", label=lab)
    lim = max(0.3, float(np.max(p_raw)))
    ax[1].plot([0, lim], [0, lim], ls="--", c="grey", lw=0.8)
    ax[1].set(xlabel="Predicted probability of loss", ylabel="Observed share lost",
              title="Reliability (2017)", xlim=(0, 0.3), ylim=(0, 0.3))
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_cancel_model.png", dpi=150)
    print("Saved results/cancel_model_metrics.csv and results/fig_cancel_model.png")


if __name__ == "__main__":
    main()
