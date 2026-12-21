"""
Step 7 - Streamlit demo for the viva (CM4607 Part A).

    streamlit run app.py

Pick a decision date, run a GA live, and see:
  * the rooms already held per night (vs capacity)
  * the GA's convergence and the 14-night policy it chooses
  * revenue, walked guests and walk risk vs no overbooking
  * for NSGA-II: the Pareto front of trade-off policies
  * what the policy would really have earned (replay on true 2017 outcomes)
"""

import numpy as np
import pandas as pd
import streamlit as st

import data_prep as dp
import optimise as opt
import simulator as sim
from cancel_model import load_snapshots

st.set_page_config(page_title="Hotel overbooking GA", layout="wide")


@st.cache_resource(show_spinner="Loading bookings...")
def load_data():
    df = dp.load_bookings()
    return df, load_snapshots(df)


@st.cache_resource(show_spinner="Training the models for this date and drawing 200 futures...")
def prepare(date, n_scen, demand_scale):
    df, snaps = load_data()
    cm, dmod = sim.prepare_models(df, date, snaps)
    state = sim.build_state(df, date, cm, dmod)
    scen = sim.draw_scenarios(state, n_scen, seed=1, demand_scale=demand_scale)
    real = sim.real_scenario(df, date, state)
    return state, scen, real


df, snaps = load_data()
st.title("Hotel overbooking with a genetic algorithm")
st.caption("City hotel, 226 rooms. Decide how many extra bookings to accept for each of the next 14 nights.")

with st.sidebar:
    st.header("Settings")
    date = st.date_input("Decision date", value=sim.DEMO_DATE.date(),
                         min_value=pd.Timestamp("2017-01-20").date(), max_value=pd.Timestamp("2017-08-16").date())
    algorithm = st.radio("Algorithm", ["Real-coded GA", "Binary GA", "NSGA-II"])
    pop = st.slider("Population size", 20, 120, 80, step=10)
    gens = st.slider("Generations", 10, 150, 60, step=10)
    walk_cost = st.slider("Walk cost (x nightly rate)", 1.0, 4.0, sim.WALK_COST, step=0.5)
    risk_cap = st.slider("Walk-risk cap per night (%)", 1, 20, int(sim.RISK_CAP * 100)) / 100
    capacity = st.number_input("Capacity (rooms)", 200, 250, sim.CAPACITY)
    demand_scale = st.select_slider("Demand multiplier", [1.0, 1.1, 1.2], value=1.0)
    seed = st.number_input("Random seed", 0, 999, 0)

T = pd.Timestamp(date)
state, scen, real = prepare(T, 200, demand_scale)
kw = {"cap": int(capacity), "walk_cost": walk_cost}

# ---- what the hotel holds today ----
nights = pd.date_range(T + pd.Timedelta(days=1), periods=dp.HORIZON, freq="D")
held = dp.nightly_counts(dp.on_the_books(df, T), T).values
c1, c2, c3 = st.columns(3)
c1.metric("Future bookings held", f"{len(state.first):,}")
c2.metric("Average chance a held booking is lost", f"{state.p_lost.mean():.1%}")
c3.metric("Expected new bookings (14 days)", f"{state.lam.sum():.0f}")
st.subheader("Rooms already held per night")
st.bar_chart(pd.DataFrame({"Rooms held": held, "Capacity": capacity},
                          index=nights.strftime("%a %d %b")), stack=False)

# ---- run the optimiser ----
if st.button("Run optimiser", type="primary"):
    none = sim.evaluate(np.zeros(dp.HORIZON, int), scen, **kw)
    if algorithm == "NSGA-II":
        with st.spinner("NSGA-II running..."):
            front = opt.run_nsga2(scen, pop, gens, int(seed), risk_cap=risk_cap, **kw)
        if len(front["revenue"]) == 0:
            st.warning("No policy met the risk cap. Try a higher cap or more generations.")
            st.stop()
        k = opt.knee_point(front["revenue"], front["walks"])
        st.subheader(f"Pareto front: {len(front['revenue'])} trade-off policies")
        pf = pd.DataFrame({"Expected walked room-nights": front["walks"],
                           "Extra revenue vs no overbooking (EUR)": front["revenue"] - none["mean_revenue"]})
        st.scatter_chart(pf, x="Expected walked room-nights", y="Extra revenue vs no overbooking (EUR)")
        policy = front["policies"][k]
        st.caption("Below: the knee point, a balanced choice on the front.")
    else:
        kind = "real" if algorithm == "Real-coded GA" else "binary"
        with st.spinner(f"{algorithm} running..."):
            r = opt.run_ga(scen, kind, pop, gens, int(seed), risk_cap=risk_cap, **kw)
        policy = r["policy"]
        st.subheader("Convergence")
        st.line_chart(pd.DataFrame({"Best fitness F(o)": r["curve"]},
                                   index=pd.RangeIndex(1, len(r["curve"]) + 1, name="Generation")))

    ev = sim.evaluate(policy, scen, **kw)
    st.subheader("Chosen policy: extra bookings allowed per night")
    st.bar_chart(pd.DataFrame({"Allowance": policy}, index=nights.strftime("%a %d %b")))
    a, b, c = st.columns(3)
    a.metric("Expected revenue vs no overbooking", f"EUR {ev['mean_revenue'] - none['mean_revenue']:+,.0f}")
    b.metric("Expected walked room-nights", f"{ev['mean_walks']:.2f}")
    c.metric("Highest nightly walk risk", f"{ev['p_walk'].max():.1%}",
             delta="within cap" if ev["p_walk"].max() <= risk_cap else "above cap", delta_color="off")

    st.subheader("Replay on what really happened after this date")
    rows = []
    for name, pol in (("Accept every real booking (what the hotel did)", np.full(dp.HORIZON, sim.MAX_ALLOWANCE)),
                      ("No overbooking", np.zeros(dp.HORIZON, int)), (algorithm, policy)):
        rr = sim.evaluate(pol, real, **kw)
        rows.append((name, round(rr["mean_revenue"]), int(rr["mean_walks"])))
    st.table(pd.DataFrame(rows, columns=["Policy", "Real revenue (EUR)", "Walked room-nights"]))
    st.caption("The data holds only bookings the hotel accepted, so the replay cannot show "
               "extra demand the hotel turned away.")
