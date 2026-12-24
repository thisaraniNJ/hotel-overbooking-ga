"""
Step 1 - Data preparation (CM4607 Part A: hotel overbooking with a GA).

What this file does, in plain terms:
  1. Loads the City Hotel bookings (79,330 rows).
  2. Builds the dates we need: arrival, booking, departure, cancellation.
  3. Removes columns that would "leak" the answer (outcome columns).
  4. Estimates the hotel's capacity from the busiest nights (226 rooms).
  5. Answers the key question for the simulator:
     "On decision date T, which bookings does the hotel hold
      for the next 14 nights?"  -> on_the_books(df, T)

Run it directly to print the checks for Step 1:
    python data_prep.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
# Accept the file under either name: hotels.csv (GitHub / TidyTuesday) or
# hotel_bookings.csv (Kaggle). Both hold the same 119,390 bookings.
DATA_PATH = next((p for p in (DATA_DIR / "hotels.csv", DATA_DIR / "hotel_bookings.csv") if p.exists()),
                 DATA_DIR / "hotels.csv")
HORIZON = 14  # number of nights planned in each decision

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
    "December": 12,
}

# Columns that reveal the outcome or are only filled in later -> never features.
LEAKAGE_COLUMNS = [
    "reservation_status",       # the outcome itself (Canceled / Check-Out / No-Show)
    "reservation_status_date",  # the date of that outcome
    "assigned_room_type",       # set at check-in
    "booking_changes",          # keeps changing until arrival
    "country",                  # 60.7% of lost City Hotel bookings are PRT vs 23.1% of stays -> suspected check-in update
    "required_car_parking_spaces",  # 0% of bookings with a parking space are lost -> recorded at check-in
]
# ID numbers with hundreds of values; they add little and are dropped.
ID_COLUMNS = ["agent", "company"]

# Features known on the day the booking is made (used by the cancellation model).
FEATURE_COLUMNS = [
    "lead_time", "arrival_date_week_number", "arrival_month", "arrival_weekday",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "meal", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "deposit_type",
    "days_in_waiting_list", "customer_type", "adr",
    "total_of_special_requests",
]
CATEGORICAL_COLUMNS = [
    "meal", "market_segment", "distribution_channel", "reserved_room_type",
    "deposit_type", "customer_type",
]

# Columns that hold the TRUE outcome. Used only as the training label and for
# the backtest. They must never be given to a model as inputs.
LABEL_COLUMNS = ["is_canceled", "outcome", "cancel_date"]


# --------------------------------------------------------------------------
# 1. Load and clean
# --------------------------------------------------------------------------
def load_bookings(path=DATA_PATH, hotel="City Hotel"):
    """Load one hotel's bookings, build the dates, and drop leakage columns."""
    raw = pd.read_csv(path)
    df = raw[raw["hotel"] == hotel].copy()

    # Dates
    df["arrival_month"] = df["arrival_date_month"].map(MONTHS)
    df["arrival_date"] = pd.to_datetime(pd.DataFrame({
        "year": df["arrival_date_year"],
        "month": df["arrival_month"],
        "day": df["arrival_date_day_of_month"],
    }))
    df["arrival_weekday"] = df["arrival_date"].dt.dayofweek  # Monday = 0
    df["stay_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["departure_date"] = df["arrival_date"] + pd.to_timedelta(df["stay_nights"], unit="D")

    # True outcome (labels) - taken from the leakage columns BEFORE dropping them
    status = df["reservation_status"]
    df["outcome"] = status.map({"Check-Out": "stayed", "Canceled": "cancelled",
                                "No-Show": "no_show"})
    status_date = pd.to_datetime(df["reservation_status_date"])
    # A cancellation frees the room from this date. No-shows never free it early.
    df["cancel_date"] = status_date.where(df["outcome"] == "cancelled")

    # Small clean-ups
    df["children"] = df["children"].fillna(0).astype(int)
    df = df[df["stay_nights"] > 0]  # 0-night stays use no room-night

    # Remove leakage and ID columns
    df = df.drop(columns=LEAKAGE_COLUMNS + ID_COLUMNS + ["hotel", "arrival_date_month"])
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    df = df.reset_index(drop=True)
    df.insert(0, "booking_id", np.arange(len(df)))
    return df


# --------------------------------------------------------------------------
# 2. Helpers: turn each booking into the nights it covers
# --------------------------------------------------------------------------
def explode_nights(bookings):
    """One row per (booking, night). A 3-night stay becomes 3 rows."""
    rep = bookings.loc[bookings.index.repeat(bookings["stay_nights"])].copy()
    offset = rep.groupby(level=0).cumcount()
    rep["night"] = rep["arrival_date"] + pd.to_timedelta(offset, unit="D")
    return rep.reset_index(drop=True)


def occupancy_by_night(df):
    """Rooms actually occupied each night (guests who stayed)."""
    stayed = df[df["outcome"] == "stayed"]
    return explode_nights(stayed).groupby("night").size()


def estimate_capacity(df):
    """Capacity = the ceiling that occupancy never goes above."""
    return int(occupancy_by_night(df).max())


# --------------------------------------------------------------------------
# 3. The key question: what does the hotel hold on decision date T?
# --------------------------------------------------------------------------
def on_the_books(df, T, horizon=HORIZON):
    """
    Bookings the hotel holds on decision date T that cover any of the nights
    T+1 ... T+horizon.

    Two kinds of booking are returned (column `in_house`):
      * in_house = True : guests who already arrived and are staying on past T.
                          Their outcome is known (they are here), so they are certain.
      * in_house = False: future arrivals, booked on or before T and not yet
                          cancelled by T. These can still cancel or not show up.
    """
    T = pd.Timestamp(T)
    first_night = T + pd.Timedelta(days=1)
    last_night = T + pd.Timedelta(days=horizon)

    covers_window = (df["arrival_date"] <= last_night) & (df["departure_date"] > first_night)

    in_house = (
        covers_window
        & (df["arrival_date"] <= T)
        & (df["outcome"] == "stayed")
    )
    future = (
        covers_window
        & (df["arrival_date"] > T)
        & (df["booking_date"] <= T)
        & (df["cancel_date"].isna() | (df["cancel_date"] > T))
    )
    held = df[in_house | future].copy()
    held["in_house"] = in_house[in_house | future]
    return held


def nightly_counts(held, T, horizon=HORIZON):
    """Room-nights held for each of the nights T+1 ... T+horizon (array of length horizon)."""
    T = pd.Timestamp(T)
    nights = pd.date_range(T + pd.Timedelta(days=1), periods=horizon, freq="D")
    if held.empty:
        return pd.Series(0, index=nights)
    counts = explode_nights(held).groupby("night").size()
    return counts.reindex(nights, fill_value=0)


def held_days_before(df, days_before=HORIZON):
    """
    For every night in the data: room-nights held `days_before` days earlier.
    Also returns the share of those that later cancelled or did not show.
    (Used for the Step 1 check and for the report's numbers.)
    """
    nights = explode_nights(df)
    snap = nights["night"] - pd.Timedelta(days=days_before)
    held = (
        (nights["booking_date"] <= snap)
        & (nights["cancel_date"].isna() | (nights["cancel_date"] > snap))
        & (nights["arrival_date"] > snap)
    )
    h = nights[held]
    out = h.groupby("night").agg(held=("booking_id", "size"),
                                 later_lost=("outcome", lambda s: (s != "stayed").sum()))
    out["lost_share"] = out["later_lost"] / out["held"]
    return out


# --------------------------------------------------------------------------
# Step 1 checks
# --------------------------------------------------------------------------
if __name__ == "__main__":
    raw_city = pd.read_csv(DATA_PATH).query("hotel == 'City Hotel'")
    print(f"City Hotel bookings (raw): {len(raw_city):,}")
    print(f"Cancelled + no-show (raw): {raw_city['is_canceled'].mean():.1%}")
    # Leakage checks (on the bookings kept, i.e. without 0-night stays): a field that is
    # filled in at check-in looks very different for lost bookings
    kept = raw_city[raw_city["stays_in_weekend_nights"] + raw_city["stays_in_week_nights"] > 0]
    prt = kept.groupby(kept["is_canceled"] == 1)["country"].apply(lambda s: (s == "PRT").mean())
    print(f"Share from Portugal - lost: {prt[True]:.1%}, stayed: {prt[False]:.1%}  -> 'country' removed")
    park = kept["required_car_parking_spaces"] > 0
    print(f"Lost share - with a parking space: {kept.loc[park, 'is_canceled'].mean():.1%} "
          f"(n={park.sum():,}), without: {kept.loc[~park, 'is_canceled'].mean():.1%}  "
          f"-> 'required_car_parking_spaces' removed")
    req = kept["total_of_special_requests"] >= 1
    ns = kept["reservation_status"] == "No-Show"
    print(f"Special requests - share of no-shows (who never arrive) with at least one: {req[ns].mean():.0%}"
          f"  -> recorded before arrival, kept")

    df = load_bookings()
    print(f"After dropping 0-night stays: {len(df):,} bookings")
    print("Outcome shares:", df["outcome"].value_counts(normalize=True).round(3).to_dict())
    leaked = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    print("Leakage columns left:", leaked if leaked else "none")

    cap = estimate_capacity(df)
    occ = occupancy_by_night(df)
    print(f"Capacity estimate: {cap} rooms "
          f"(95th percentile of occupancy: {occ.quantile(0.95):.0f})")

    snap = held_days_before(df)
    # Skip the first 14 nights (their snapshot date is before the data starts)
    # and nights after the last arrival date (only partly covered).
    first_ok = df["arrival_date"].min() + pd.Timedelta(days=HORIZON)
    snap = snap[(snap.index >= first_ok) & (snap.index <= df["arrival_date"].max())]
    print(f"Room-nights held 14 days before a night: {snap['held'].mean():.1f} on average")
    print(f"Share of those later lost (cancel/no-show): {snap['lost_share'].mean():.1%} "
          f"(10th-90th pct: {snap['lost_share'].quantile(0.1):.1%} - "
          f"{snap['lost_share'].quantile(0.9):.1%})")
    by_year = snap.groupby(snap.index.year)["lost_share"].mean()
    print("Share later lost, by year:", {y: f"{v:.1%}" for y, v in by_year.items()})

    T = pd.Timestamp("2017-03-01")
    held = on_the_books(df, T)
    counts = nightly_counts(held, T)
    print(f"\nExample: decision date {T.date()}")
    print(f"  bookings held: {len(held):,} ({held['in_house'].sum()} in-house)")
    print("  room-nights held per night:", counts.tolist())
