"""
Step 1 - Data preparation (CM4607 Part A: hotel overbooking with a GA).

What this file does:
  1. Loads the City Hotel bookings (79,330 rows).
  2. Works out the dates we need (arrival, booking, departure, cancel).
  3. Removes columns that give away the answer.
  4. Estimates the hotel capacity from the busiest night (226 rooms).
  5. Finds which bookings the hotel holds on a given day for the next
     14 nights -> on_the_books(df, T)

Run it directly to see the Step 1 checks:
    python data_prep.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Settings
DATA_DIR = Path(__file__).parent / "data"
# The file may be named hotels.csv or hotel_bookings.csv. Same data.
DATA_PATH = next((p for p in (DATA_DIR / "hotels.csv", DATA_DIR / "hotel_bookings.csv") if p.exists()),
                 DATA_DIR / "hotels.csv")
HORIZON = 14  # how many nights we plan ahead

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
    "December": 12,
}

# These columns give away the result or are only filled in later, so we don't use them as features.
LEAKAGE_COLUMNS = [
    "reservation_status",       # the actual outcome
    "reservation_status_date",  # date of the outcome
    "assigned_room_type",       # only set at check-in
    "booking_changes",          # keeps changing until the guest arrives
    "country",                  # 60.7% of lost bookings are PRT vs 23.1% of stays, so it is probably updated at check-in
]
# ID columns with hundreds of values. Not useful, so we drop them.
ID_COLUMNS = ["agent", "company"]

# Things we already know on the booking day (used by the cancel model).
FEATURE_COLUMNS = [
    "lead_time", "arrival_date_week_number", "arrival_month", "arrival_weekday",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "meal", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "deposit_type",
    "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
]
CATEGORICAL_COLUMNS = [
    "meal", "market_segment", "distribution_channel", "reserved_room_type",
    "deposit_type", "customer_type",
]

# Columns with the real result. We only use them as labels and for the
# backtest, never as model inputs.
LABEL_COLUMNS = ["is_canceled", "outcome", "cancel_date"]


# 1. Load and clean
def load_bookings(path=DATA_PATH, hotel="City Hotel"):
    """Load one hotel's bookings, add the dates and drop the leaky columns."""
    raw = pd.read_csv(path)
    df = raw[raw["hotel"] == hotel].copy()

    # make the date columns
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

    # real result (the labels). We take it before dropping the leaky columns
    status = df["reservation_status"]
    df["outcome"] = status.map({"Check-Out": "stayed", "Canceled": "cancelled",
                                "No-Show": "no_show"})
    status_date = pd.to_datetime(df["reservation_status_date"])
    # the room is free from this date. A no-show never frees it early.
    df["cancel_date"] = status_date.where(df["outcome"] == "cancelled")

    # small fixes
    df["children"] = df["children"].fillna(0).astype(int)
    df = df[df["stay_nights"] > 0]  # 0-night stays don't use a room, so remove them

    # drop the leaky and ID columns
    df = df.drop(columns=LEAKAGE_COLUMNS + ID_COLUMNS + ["hotel", "arrival_date_month"])
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    df = df.reset_index(drop=True)
    df.insert(0, "booking_id", np.arange(len(df)))
    return df


# 2. Helpers: turn bookings into nights
def explode_nights(bookings):
    """One row for each night of each booking, so a 3-night stay gives 3 rows."""
    rep = bookings.loc[bookings.index.repeat(bookings["stay_nights"])].copy()
    offset = rep.groupby(level=0).cumcount()
    rep["night"] = rep["arrival_date"] + pd.to_timedelta(offset, unit="D")
    return rep.reset_index(drop=True)


def occupancy_by_night(df):
    """Rooms used each night (only guests who really stayed)."""
    stayed = df[df["outcome"] == "stayed"]
    return explode_nights(stayed).groupby("night").size()


def estimate_capacity(df):
    """Capacity = the highest occupancy we ever see."""
    return int(occupancy_by_night(df).max())


# 3. What does the hotel hold on day T?
def on_the_books(df, T, horizon=HORIZON):
    """
    Bookings held on day T that cover any of the nights T+1 ... T+horizon.

    The `in_house` column splits them in two:
      * True : guests already in the hotel and staying past T, so they are sure.
      * False: future guests who booked by T and have not cancelled yet. They
               can still cancel or not show up.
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
    """Room-nights held for each night from T+1 to T+horizon."""
    T = pd.Timestamp(T)
    nights = pd.date_range(T + pd.Timedelta(days=1), periods=horizon, freq="D")
    if held.empty:
        return pd.Series(0, index=nights)
    counts = explode_nights(held).groupby("night").size()
    return counts.reindex(nights, fill_value=0)


def held_days_before(df, days_before=HORIZON):
    """
    For each night, count the room-nights held `days_before` days earlier,
    and the share of those that were lost later (cancel or no-show).
    Used for the Step 1 check and the numbers in the report.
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


# Step 1 checks
if __name__ == "__main__":
    raw_city = pd.read_csv(DATA_PATH).query("hotel == 'City Hotel'")
    print(f"City Hotel bookings (raw): {len(raw_city):,}")
    print(f"Cancelled + no-show (raw): {raw_city['is_canceled'].mean():.1%}")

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
    # skip the first 14 nights (the snapshot would be before the data starts)
    # and the nights after the last arrival date (only partly covered)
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
