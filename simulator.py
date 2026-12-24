"""
Step 4 - Monte Carlo booking simulator = the GA's fitness function (CM4607 Part A).

Given a 14-night overbooking policy (extra bookings allowed per night), the
simulator plays out many possible futures and reports revenue, walked guests
and the chance of walking anyone on each night.

How one future (scenario) is played out:
  1. Start from the bookings held on decision date T. Each has a cancellation
     probability from the cancellation model; draw whether it is lost and on
     which day it frees its room.
  2. For each of the next 14 days, new booking requests arrive (Poisson, mean
     from the demand forecast). Each request is a real short-lead booking
     sampled from the booking pool (stay length, nightly rate, lost or not).
  3. A request is accepted only if every night of its stay is below
     capacity + allowance for that night.
  4. Lost bookings free their rooms on their cancellation day, so later
     requests can take them. A no-show or arrival-day loss frees nothing in
     time to resell - the room just stays empty. This is why overbooking pays.
  5. On each night: guests staying that night (everyone who turned up);
     walked = max(0, guests - capacity).
  6. Revenue = nightly rates of guests who stay - (1 + walk cost) x walked
     x the night's mean rate (a walked guest pays nothing and the hotel pays
     compensation).

Speed: all random numbers are drawn once per decision date ("common random
numbers"), and every policy is scored on the same futures by a numba kernel.

Run:  python simulator.py   -> sanity checks + results/fig_uniform_tradeoff.png
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import data_prep as dp
from cancel_model import add_snapshot_features, load_snapshots, CancelModel
from demand_model import DemandModel

RESULTS = Path(__file__).parent / "results"
CAPACITY = 226
WALK_COST = 2.0          # compensation per walked room-night, x the nightly rate
RISK_CAP = 0.05          # max chance of walking anyone on a night
MAX_ALLOWANCE = 63       # 6-bit gene
PENALTY = 1e6            # euros per unit of walk-risk above the cap (per night)
NEVER = 10_000           # "cancellation day" of a loss that frees nothing in time to resell
TIE_BREAK = 1.0          # euros per unit of allowance: among equal policies, prefer the smaller one


# --------------------------------------------------------------------------
# State on decision date T (only information known at T)
# --------------------------------------------------------------------------
@dataclass
class State:
    T: pd.Timestamp
    horizon: int
    inh_count: np.ndarray     # in-house guests per night (certain)
    inh_adr: np.ndarray       # their nightly rates summed per night
    first: np.ndarray         # held future bookings: first night index (1..H)
    last: np.ndarray          # last night index inside the window
    adr: np.ndarray
    p_lost: np.ndarray        # calibrated probability of being lost
    lam: np.ndarray           # expected new bookings per arrival offset 1..H
    pool: pd.DataFrame        # real short-lead bookings to sample requests from
    cancel_pmf: np.ndarray    # when lost bookings free their rooms (days before arrival)


def _window_index(arrival, nights, T, horizon):
    first = (arrival - T).dt.days.to_numpy()
    last = np.minimum(first + nights.to_numpy() - 1, horizon)
    return first, last


def build_state(df, T, cancel_model, demand_model, horizon=dp.HORIZON):
    """Everything the simulator needs on date T. No future outcomes are used: only what
    was known on T (who had already arrived, and which bookings were already cancelled)."""
    T = pd.Timestamp(T)
    held = dp.on_the_books(df, T)
    inh = held[held["in_house"]]
    fut = held[~held["in_house"]]

    # in-house guests: nights from T+1 until they leave
    inh_count = np.zeros(horizon)
    inh_adr = np.zeros(horizon)
    leave = np.minimum((inh["departure_date"] - T).dt.days.to_numpy() - 1, horizon)
    for nights_left, rate in zip(leave, inh["adr"].to_numpy()):
        inh_count[:nights_left] += 1
        inh_adr[:nights_left] += rate

    first, last = _window_index(fut["arrival_date"], fut["stay_nights"], T, horizon)
    p_lost = cancel_model.predict(add_snapshot_features(fut, T))
    lam = demand_model.predict_for_date(df, T, horizon)
    return State(T, horizon, inh_count, inh_adr, first, last, fut["adr"].to_numpy(),
                 p_lost, lam, demand_model.pool, demand_model.cancel_pmf)


def prepare_models(df, T, snaps=None):
    """Train both models with data known on date T."""
    snaps = load_snapshots(df) if snaps is None else snaps
    return CancelModel().fit(snaps, T), DemandModel().fit(df, T)


# --------------------------------------------------------------------------
# Scenarios (common random numbers)
# --------------------------------------------------------------------------
@dataclass
class Scenarios:
    horizon: int
    base_by_day: np.ndarray   # [S, H, H] rooms held by existing bookings at the start of day d, night n
    base_show: np.ndarray     # [S, H] existing guests who arrive, per night
    base_adr: np.ndarray      # [S, H] their nightly rates summed
    ptr: np.ndarray           # requests of scenario s are ptr[s] .. ptr[s+1]-1
    rday: np.ndarray          # day the request is made (1..H)
    rfirst: np.ndarray
    rlast: np.ndarray
    radr: np.ndarray
    rlost: np.ndarray
    rcday: np.ndarray         # day a lost request frees its rooms


def _scenarios_from_draws(state, lost, cday, req_rows):
    """Turn drawn outcomes into the arrays the kernel needs."""
    H = state.horizon
    S = lost.shape[0]
    nights = np.arange(1, H + 1)
    cover = (state.first[:, None] <= nights[None, :]) & (state.last[:, None] >= nights[None, :])  # [B, H]
    cover = cover.astype(np.float64)
    days = np.arange(1, H + 1)
    alive = (~lost[:, None, :]) | (cday[:, None, :] > days[None, :, None])                      # [S, H(day), B]
    base_by_day = np.einsum("sdb,bn->sdn", alive.astype(np.float64), cover) + state.inh_count[None, None, :]
    show = (~lost).astype(np.float64)
    base_show = show @ cover + state.inh_count[None, :]
    base_adr = (show * state.adr[None, :]) @ cover + state.inh_adr[None, :]

    ptr = np.zeros(S + 1, dtype=np.int64)
    cols = {k: [] for k in ("rday", "rfirst", "rlast", "radr", "rlost", "rcday")}
    for s, r in enumerate(req_rows):
        ptr[s + 1] = ptr[s] + len(r["rday"])
        for k in cols:
            cols[k].append(r[k])
    cat = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    return Scenarios(H, np.rint(base_by_day).astype(np.int32), np.rint(base_show).astype(np.int32),
                     base_adr, ptr, cat["rday"].astype(np.int64), cat["rfirst"].astype(np.int64),
                     cat["rlast"].astype(np.int64), cat["radr"].astype(np.float64),
                     cat["rlost"].astype(np.bool_), cat["rcday"].astype(np.int64))


def draw_scenarios(state, n_scenarios=200, seed=0, demand_scale=1.0):
    """Draw all random outcomes once; every policy is then scored on these."""
    rng = np.random.default_rng(seed)
    H, S, B = state.horizon, n_scenarios, len(state.first)

    # existing bookings: lost or not, and the day they free their room
    lost = rng.random((S, B)) < state.p_lost[None, :]
    cdf = np.cumsum(state.cancel_pmf)
    cday = np.empty((S, B), dtype=np.int64)
    for i, a in enumerate(state.first):              # days-before must be < a
        trunc = cdf[a - 1]
        db = np.minimum(np.searchsorted(cdf, rng.random(S) * trunc, side="right"), a - 1)
        cday[:, i] = np.where(db == 0, NEVER, a - db)     # arrival-day loss: too late to resell

    # new requests, sampled from real short-lead bookings
    pool = state.pool
    month = np.array([(state.T + pd.Timedelta(days=a)).month for a in range(1, H + 1)])
    req_rows = []
    for s in range(S):
        parts = {k: [] for k in ("rday", "rfirst", "rlast", "radr", "rlost", "rcday")}
        counts = rng.poisson(state.lam * demand_scale)
        for a in range(1, H + 1):
            n = counts[a - 1]
            if n == 0:
                continue
            cand = pool[(pool["lead_time"] < a) & (pool["month"] == month[a - 1])]
            if len(cand) < 50:
                cand = pool[pool["lead_time"] < a]
            rows = cand.iloc[rng.integers(0, len(cand), n)]
            lead = rows["lead_time"].to_numpy()
            parts["rday"].append(a - lead)
            parts["rfirst"].append(np.full(n, a))
            parts["rlast"].append(np.minimum(a + rows["stay_nights"].to_numpy() - 1, H))
            parts["radr"].append(rows["adr"].to_numpy())
            parts["rlost"].append(rows["lost"].to_numpy().astype(bool))
            db = rows["db"].to_numpy()
            parts["rcday"].append(np.where(db == 0, NEVER, a - db))
        r = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in parts.items()}
        order = np.lexsort((rng.random(len(r["rday"])), r["rday"]))   # by day, random within a day
        req_rows.append({k: v[order] for k, v in r.items()})
    return _scenarios_from_draws(state, lost, cday, req_rows)


# --------------------------------------------------------------------------
# The kernel (compiled with numba)
# --------------------------------------------------------------------------
@njit(cache=True)
def _kernel(policy, cap, walk_cost, base_by_day, base_show, base_adr,
            ptr, rday, rfirst, rlast, radr, rlost, rcday):
    S, H = base_show.shape
    revenue = np.zeros(S)
    walks = np.zeros((S, H), dtype=np.int32)
    max_req = 1
    for s in range(S):
        max_req = max(max_req, ptr[s + 1] - ptr[s])
    acc = np.zeros(H + 2, dtype=np.int32)
    show_add = np.zeros(H + 2, dtype=np.int32)
    adr_add = np.zeros(H + 2)
    p_first = np.zeros(max_req, dtype=np.int64)
    p_last = np.zeros(max_req, dtype=np.int64)
    p_day = np.zeros(max_req, dtype=np.int64)
    for s in range(S):
        acc[:] = 0
        show_add[:] = 0
        adr_add[:] = 0.0
        n_pend = 0
        r = ptr[s]
        end = ptr[s + 1]
        for d in range(1, H + 1):
            # accepted bookings that cancel today free their rooms
            for j in range(n_pend):
                if p_day[j] == d:
                    for n in range(p_first[j], p_last[j] + 1):
                        acc[n] -= 1
                    p_day[j] = -1
            # requests made today, in random order
            while r < end and rday[r] == d:
                a = rfirst[r]
                e = rlast[r]
                ok = True
                for n in range(a, e + 1):
                    if base_by_day[s, d - 1, n - 1] + acc[n] >= cap + policy[n - 1]:
                        ok = False
                        break
                if ok:
                    for n in range(a, e + 1):
                        acc[n] += 1
                    if rlost[r]:
                        eff = rcday[r] if rcday[r] > d else d + 1
                        if eff <= H:
                            p_first[n_pend] = a
                            p_last[n_pend] = e
                            p_day[n_pend] = eff
                            n_pend += 1
                    else:
                        for n in range(a, e + 1):
                            show_add[n] += 1
                            adr_add[n] += radr[r]
                r += 1
        rev = 0.0
        for n in range(1, H + 1):
            shows = base_show[s, n - 1] + show_add[n]
            adr_sum = base_adr[s, n - 1] + adr_add[n]
            w = shows - cap if shows > cap else 0
            walks[s, n - 1] = w
            mean_rate = adr_sum / shows if shows > 0 else 0.0
            rev += adr_sum - (1.0 + walk_cost) * w * mean_rate
        revenue[s] = rev
    return revenue, walks


def evaluate(policy, scen, cap=CAPACITY, walk_cost=WALK_COST):
    """Score one policy on all scenarios."""
    policy = np.asarray(np.rint(policy), dtype=np.int64)
    revenue, walks = _kernel(policy, cap, walk_cost, scen.base_by_day, scen.base_show,
                             scen.base_adr, scen.ptr, scen.rday, scen.rfirst, scen.rlast,
                             scen.radr, scen.rlost, scen.rcday)
    return {"mean_revenue": revenue.mean(), "std_revenue": revenue.std(),
            "mean_walks": walks.sum(axis=1).mean(), "p_walk": (walks > 0).mean(axis=0),
            "p_any_walk": (walks.sum(axis=1) > 0).mean()}   # walk on at least one of the nights


def fitness(policy, scen, cap=CAPACITY, walk_cost=WALK_COST, risk_cap=RISK_CAP):
    """F(o) = mean revenue - penalty for nights above the walk-risk cap
    - a tiny tie-break that prefers smaller allowances (to maximise)."""
    r = evaluate(policy, scen, cap, walk_cost)
    over = np.maximum(0.0, r["p_walk"] - risk_cap).sum()
    return r["mean_revenue"] - PENALTY * over - TIE_BREAK * np.rint(policy).sum(), r


# --------------------------------------------------------------------------
# Backtest: replay ONE real future (true outcomes) for a policy
# --------------------------------------------------------------------------
def real_scenario(df, T, state):
    """The future that really happened after T, in the kernel's format."""
    T = pd.Timestamp(T)
    H = state.horizon
    held = dp.on_the_books(df, T)
    fut = held[~held["in_house"]]
    lost = (fut["outcome"] != "stayed").to_numpy()[None, :]
    a = (fut["arrival_date"] - T).dt.days.to_numpy()
    c = (fut["cancel_date"] - T).dt.days.to_numpy()
    cancelled_early = (fut["outcome"].to_numpy() == "cancelled") & (np.nan_to_num(c, nan=0) < a)
    cday = np.where(cancelled_early, np.clip(np.nan_to_num(c, nan=1), 1, a), NEVER).astype(np.int64)[None, :]

    last_night = T + pd.Timedelta(days=H)
    new = df[(df["booking_date"] > T) & (df["arrival_date"] > T) & (df["arrival_date"] <= last_night)]
    new = new.sort_values(["booking_date", "booking_id"])
    ra = (new["arrival_date"] - T).dt.days.to_numpy()
    rday = (new["booking_date"] - T).dt.days.to_numpy()
    rc = (new["cancel_date"] - T).dt.days.to_numpy()
    rlost = (new["outcome"] != "stayed").to_numpy()
    rc = np.nan_to_num(rc, nan=0)
    early = (new["outcome"].to_numpy() == "cancelled") & (rc < ra)
    rcday = np.where(early, np.clip(rc, rday, ra), NEVER)
    req = {"rday": rday, "rfirst": ra, "rlast": np.minimum(ra + new["stay_nights"].to_numpy() - 1, H),
           "radr": new["adr"].to_numpy(), "rlost": rlost, "rcday": rcday}
    return _scenarios_from_draws(state, lost, cday, [req])


# --------------------------------------------------------------------------
# Sanity checks + trade-off figure
# --------------------------------------------------------------------------
DEMO_DATE = pd.Timestamp("2017-07-12")   # summer peak: capacity binds


def main():
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(exist_ok=True)
    df = dp.load_bookings()
    cm, dmod = prepare_models(df, DEMO_DATE)
    state = build_state(df, DEMO_DATE, cm, dmod)
    print(f"Decision date {DEMO_DATE.date()}: {len(state.first)} future bookings held, "
          f"mean loss probability {state.p_lost.mean():.1%}, "
          f"expected new bookings over 14 days {state.lam.sum():.0f}")

    t0 = time.time()
    scen = draw_scenarios(state, 200, seed=1)
    print(f"Drew 200 scenarios in {time.time() - t0:.1f} s")
    evaluate(np.zeros(dp.HORIZON), scen)                     # compile once
    t0 = time.time()
    for _ in range(200):
        evaluate(np.full(dp.HORIZON, 20), scen)
    print(f"Speed: {(time.time() - t0) / 200 * 1000:.2f} ms per policy (200 scenarios)")

    zero = evaluate(np.zeros(dp.HORIZON), scen)
    full = evaluate(np.full(dp.HORIZON, MAX_ALLOWANCE), scen)
    again = evaluate(np.full(dp.HORIZON, 20), draw_scenarios(state, 200, seed=1))
    same = evaluate(np.full(dp.HORIZON, 20), scen)
    print(f"Check all-0 : walks {zero['mean_walks']:.2f}, max walk risk {zero['p_walk'].max():.1%}")
    print(f"Check all-63: walks {full['mean_walks']:.2f}, max walk risk {full['p_walk'].max():.1%}")
    print(f"Check same seed gives same result: {np.isclose(again['mean_revenue'], same['mean_revenue'])}")

    grid = list(range(0, 11)) + [12, 15, 20, 30, 45, 63]
    rows = []
    for o in grid:
        r = evaluate(np.full(dp.HORIZON, o), scen)
        rows.append((o, r["mean_revenue"], r["mean_walks"], r["p_walk"].max()))
    tr = pd.DataFrame(rows, columns=["allowance", "mean_revenue", "mean_walks", "max_p_walk"])
    tr.to_csv(RESULTS / "uniform_tradeoff.csv", index=False)
    print(tr.round(2).to_string(index=False))

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(tr["allowance"], tr["mean_revenue"] / 1000, marker="o", label="Expected revenue")
    ax1.set(xlabel="Same allowance on every night (extra bookings)", ylabel="Expected revenue (EUR thousand)")
    ax2 = ax1.twinx()
    ax2.plot(tr["allowance"], tr["max_p_walk"] * 100, marker="s", color="tab:red", label="Highest walk risk")
    ax2.axhline(RISK_CAP * 100, ls="--", color="tab:red", lw=0.8)
    ax2.set_ylabel("Highest nightly walk risk (%)")
    ax1.set_title(f"One allowance for all nights: revenue vs risk ({DEMO_DATE.date()})")
    fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.15), fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_uniform_tradeoff.png", dpi=150)
    print("Saved results/uniform_tradeoff.csv and results/fig_uniform_tradeoff.png")


if __name__ == "__main__":
    main()
