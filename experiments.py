"""
Step 6 - Experiments for the report (CM4607 Part A, syllabus week 5).

  E1  Parameter tuning (population, crossover rate, mutation rate)
  E2  Binary GA vs real-coded GA, 30 independent runs each
  E3  GA vs baselines (+ random search with the same budget), re-checked on
      1,000 fresh scenarios
  E4  NSGA-II, 30 runs: Pareto front + hypervolume
  E5  Backtest on real 2017 bookings (8 busy decision dates)
  E6  Sensitivity: walk cost, risk cap, capacity, demand
  E7  Adaptive re-planning over 7 consecutive days (learning outcome LO2)

Every result is saved to results/ as a CSV (raw numbers) and a PNG (figure),
and results/summary.txt collects the key numbers for the report.

Run:  python experiments.py           (full, 15 minutes to over an hour on a laptop)
      python experiments.py --quick   (small version to check it works; saved in
                                       results/quick/ so the full results are kept)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from pymoo.indicators.hv import HV
from scipy.stats import mannwhitneyu

import data_prep as dp
import simulator as sim
import optimise as opt
from cancel_model import load_snapshots

RESULTS = Path(__file__).parent / "results"
QUICK = "--quick" in sys.argv
if QUICK:
    RESULTS = RESULTS / "quick"                # never overwrite the full results
N_RUNS = 5 if QUICK else 30
TUNE_RUNS = 2 if QUICK else 5
N_JOBS = -1                                    # use all CPU cores
BACKTEST_DATES = ["2017-03-22", "2017-04-12", "2017-05-17", "2017-06-14",
                  "2017-07-12", "2017-07-26", "2017-08-02", "2017-08-09"]
if QUICK:
    BACKTEST_DATES = BACKTEST_DATES[3:5]
SUMMARY = []


def note(line=""):
    print(line, flush=True)
    SUMMARY.append(line)


def setup(df, snaps, T, n_scen=200, seed=1, demand_scale=1.0):
    cm, dmod = sim.prepare_models(df, T, snaps)
    state = sim.build_state(df, T, cm, dmod)
    return state, sim.draw_scenarios(state, n_scen, seed=seed, demand_scale=demand_scale)


# --------------------------------------------------------------------------
def e1_tuning(scen):
    note("E1 Parameter tuning (50 generations, median of runs)")
    grid = [(pop, pc, pm) for pop in (50, 100) for pc in (0.7, 0.9) for pm in (1.0, 2.0)]
    jobs = [(kind, pop, pc, pm, seed) for kind in ("binary", "real")
            for pop, pc, pm in grid for seed in range(TUNE_RUNS)]
    out = Parallel(n_jobs=N_JOBS)(
        delayed(opt.run_ga)(scen, kind, pop, 50, seed, pc, pm) for kind, pop, pc, pm, seed in jobs)
    rows = [(k, pop, pc, pm, s, r["fitness"]) for (k, pop, pc, pm, s), r in zip(jobs, out)]
    t = pd.DataFrame(rows, columns=["encoding", "pop_size", "crossover", "mutation_x_1_over_L", "seed", "fitness"])
    t.to_csv(RESULTS / "e1_tuning_runs.csv", index=False)
    med = t.groupby(["encoding", "pop_size", "crossover", "mutation_x_1_over_L"])["fitness"].median().reset_index()
    med.to_csv(RESULTS / "e1_tuning_median.csv", index=False)
    best = {}
    for enc, g in med.groupby("encoding"):
        b = g.sort_values(["fitness", "pop_size"], ascending=[False, True]).iloc[0]
        best[enc] = (int(b.pop_size), float(b.crossover), float(b.mutation_x_1_over_L))
        note(f"  {enc}: best setting pop={best[enc][0]}, crossover={best[enc][1]}, "
             f"mutation={best[enc][2]}/L, median fitness {b.fitness:,.0f}")
    return best


def e2_binary_vs_real(scen, best):
    note(f"E2 Binary vs real-coded GA ({N_RUNS} runs each, 100 generations)")
    jobs = [(kind, seed) for kind in ("binary", "real") for seed in range(100, 100 + N_RUNS)]
    out = Parallel(n_jobs=N_JOBS)(
        delayed(opt.run_ga)(scen, kind, best[kind][0], 100, seed, best[kind][1], best[kind][2])
        for kind, seed in jobs)
    final = pd.DataFrame([(k, s, r["fitness"], str(r["policy"].tolist())) for (k, s), r in zip(jobs, out)],
                         columns=["encoding", "seed", "fitness", "policy"])
    final.to_csv(RESULTS / "e2_final_fitness.csv", index=False)
    curves = {k: np.array([r["curve"] for (kk, _), r in zip(jobs, out) if kk == k]) for k in ("binary", "real")}
    best_known = final["fitness"].max()
    # "reaching the best known" = ending within EUR 1 of the best fitness found (one unit of the
    # EUR 1 tie-break), so a run is not counted as failing over a tie-break-sized difference
    for k in ("binary", "real"):
        f = final.loc[final.encoding == k, "fitness"]
        c = curves[k]
        reach = [(np.argmax(row >= best_known - 1) + 1) if (row >= best_known - 1).any() else np.nan for row in c]
        note(f"  {k}: mean {f.mean():,.1f}, std {f.std():,.1f}, best {f.max():,.0f}, worst {f.min():,.0f}; "
             f"runs reaching the best known: {(f >= best_known - 1).mean():.0%}; "
             f"median generations to reach it: {np.nanmedian(reach) if np.isfinite(np.nanmedian(reach)) else 'n/a'}")
    p = mannwhitneyu(final.loc[final.encoding == "binary", "fitness"],
                     final.loc[final.encoding == "real", "fitness"]).pvalue
    note(f"  Wilcoxon rank-sum (Mann-Whitney U) p-value: {p:.4g}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, colour in (("binary", "tab:orange"), ("real", "tab:blue")):
        c = curves[k]
        gen = np.arange(1, c.shape[1] + 1)
        mean, std = c.mean(0), c.std(0)
        ax[0].plot(gen, mean / 1000, color=colour, label=f"{k}-coded GA (mean)")
        ax[0].fill_between(gen, (mean - std) / 1000, (mean + std) / 1000, color=colour, alpha=0.2)
    lo = min(np.percentile(curves["binary"][:, 5:], 5), np.percentile(curves["real"][:, 5:], 5))
    ax[0].set(xlabel="Generation", ylabel="Best fitness F(o) (EUR thousand)",
              title="Convergence (mean +/- 1 std)", ylim=(lo / 1000, best_known / 1000 + 0.15))
    ax[0].legend()
    data = [final.loc[final.encoding == k, "fitness"] / 1000 for k in ("binary", "real")]
    try:                                   # matplotlib 3.9+
        ax[1].boxplot(data, tick_labels=["Binary GA", "Real-coded GA"])
    except TypeError:                      # older matplotlib
        ax[1].boxplot(data, labels=["Binary GA", "Real-coded GA"])
    ax[1].set(ylabel="Final fitness F(o) (EUR thousand)", title=f"Final result of {N_RUNS} runs")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_e2_convergence.png", dpi=150)
    winner = final.sort_values("fitness", ascending=False).iloc[0]
    return np.array(eval(winner.policy)), int(sum(r["n_evals"] for r in out) / len(out))


def e3_baselines(scen, state, ga_policy, budget):
    note("E3 GA vs baselines (scored on the search scenarios and on 1,000 fresh ones)")
    fresh = sim.draw_scenarios(state, 1000, seed=999)
    policies = opt.baseline_policies(scen)
    rs = [opt.random_search(scen, budget, seed=s) for s in range(3 if QUICK else 5)]
    policies["Random search (same budget, best of runs)"] = max(rs, key=lambda x: x[1])[0]
    policies["Genetic algorithm"] = ga_policy
    rows = []
    for name, pol in policies.items():
        for label, sc in (("search", scen), ("fresh", fresh)):
            f, r = sim.fitness(pol, sc)
            rows.append((name, label, r["mean_revenue"], r["mean_walks"], r["p_walk"].max(),
                         int((r["p_walk"] > sim.RISK_CAP).sum()), r["p_any_walk"], f,
                         str(np.asarray(pol).tolist())))
    t = pd.DataFrame(rows, columns=["policy", "scenarios", "mean_revenue", "mean_walked_room_nights",
                                    "max_night_walk_risk", "nights_over_risk_cap", "walk_risk_any_of_14_nights",
                                    "fitness", "allowances"])
    t.to_csv(RESULTS / "e3_baselines.csv", index=False)
    base = t[(t.policy == "No overbooking") & (t.scenarios == "fresh")].mean_revenue.iloc[0]
    for _, r in t[t.scenarios == "fresh"].iterrows():
        note(f"  {r.policy}: revenue {r.mean_revenue:,.0f} ({r.mean_revenue - base:+,.0f} vs none), "
             f"walks {r.mean_walked_room_nights:.2f}, max risk {r.max_night_walk_risk:.1%}, "
             f"nights over cap {r.nights_over_risk_cap}, risk of a walk on any of the 14 nights "
             f"{r.walk_risk_any_of_14_nights:.1%}")
    f = t[t.scenarios == "fresh"].copy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [n.replace(" (", "\n(") for n in f.policy]
    ax[0].barh(names, f.mean_revenue - base, color="tab:blue")
    ax[0].axvline(0, color="grey", lw=0.8)
    ax[0].set(xlabel="Revenue vs no overbooking (EUR, 14 nights)", title="Extra revenue")
    ax[1].barh(names, f.max_night_walk_risk * 100, color="tab:red")
    ax[1].axvline(sim.RISK_CAP * 100, color="black", ls="--", lw=0.8)
    ax[1].set(xlabel="Highest nightly walk risk (%)", title="Risk (dashed line = 5% cap)")
    ax[1].set_yticklabels([])
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_e3_baselines.png", dpi=150)


def e4_nsga2(scen):
    note(f"E4 NSGA-II ({N_RUNS} runs, population 100, 150 generations)")
    fronts = Parallel(n_jobs=N_JOBS)(delayed(opt.run_nsga2)(scen, 100, 150, seed)
                                     for seed in range(200, 200 + N_RUNS))
    r0 = sim.evaluate(np.zeros(dp.HORIZON, int), scen)["mean_revenue"]
    w_max = max(f["walks"].max() for f in fronts if len(f["walks"])) * 1.1
    hv = HV(ref_point=np.array([-(r0 - 1.0), w_max]))
    hvs = [hv(np.c_[-f["revenue"], f["walks"]]) if len(f["revenue"]) else 0.0 for f in fronts]
    pd.DataFrame({"seed": range(200, 200 + N_RUNS), "hypervolume": hvs,
                  "n_points": [len(f["revenue"]) for f in fronts]}).to_csv(RESULTS / "e4_hypervolume.csv", index=False)
    note(f"  Hypervolume: mean {np.mean(hvs):.2f}, std {np.std(hvs):.2f} "
         f"(reference point: no-overbooking revenue, {w_max:.2f} walked room-nights)")
    bestf = fronts[int(np.argmax(hvs))]
    k = opt.knee_point(bestf["revenue"], bestf["walks"])
    pts = pd.DataFrame({"revenue": bestf["revenue"], "walks": bestf["walks"],
                        "allowances": [str(p.tolist()) for p in bestf["policies"]]})
    # "revenue" is the objective (revenue minus the EUR 1-per-allowance tie-break); add it back
    pts["pure_revenue"] = pts["revenue"] + bestf["policies"].sum(axis=1) * sim.TIE_BREAK
    pts.to_csv(RESULTS / "e4_pareto_front.csv", index=False)
    note(f"  Runs: {min(len(f['revenue']) for f in fronts)} to {max(len(f['revenue']) for f in fronts)} "
         f"non-dominated policies per run")
    note(f"  Best front: {len(pts)} policies, extra revenue (objective) {pts.revenue.min() - r0:+,.0f} to "
         f"{pts.revenue.max() - r0:+,.0f}, pure revenue {pts.pure_revenue.min() - r0:+,.0f} to "
         f"{pts.pure_revenue.max() - r0:+,.0f}, walks {pts.walks.min():.3f} to {pts.walks.max():.3f}")
    note(f"  Knee point: extra revenue (objective) {pts.revenue[k] - r0:+,.0f}, pure revenue "
         f"{pts.pure_revenue[k] - r0:+,.0f}, walks {pts.walks[k]:.3f}, allowances {pts.allowances[k]}")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for f in fronts:
        ax.scatter(f["walks"], f["revenue"] - r0, s=6, color="lightgrey")
    ax.plot(pts.walks, pts.revenue - r0, marker="o", ms=4, color="tab:blue", label="Best run's Pareto front")
    ax.scatter([pts.walks[k]], [pts.revenue[k] - r0], s=110, facecolors="none", edgecolors="tab:red",
               linewidths=2, label="Knee point", zorder=5)
    ax.set(xlabel="Expected walked room-nights (14 nights)", ylabel="Revenue vs no overbooking (EUR)",
           title="NSGA-II: revenue vs walked guests (all runs grey)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_e4_pareto.png", dpi=150)


def real_lost(df, T):
    """How many future bookings held on date T were really lost (cancelled or no-show)."""
    held = dp.on_the_books(df, T)
    return int((held.loc[~held["in_house"], "outcome"] != "stayed").sum())


def e5_backtest(df, snaps, best):
    note("E5 Backtest: policy chosen on date T, then replayed on what really happened")
    rows, calib = [], []
    for T in BACKTEST_DATES:
        state, scen = setup(df, snaps, T)
        ga = max((opt.run_ga(scen, "real", *best["real"][:1], 100, s, best["real"][1], best["real"][2])
                  for s in range(3)), key=lambda r: r["fitness"])
        real = sim.real_scenario(df, T, state)
        pols = {"Accept every real booking (what the hotel did)": np.full(dp.HORIZON, sim.MAX_ALLOWANCE),
                "No overbooking": np.zeros(dp.HORIZON, int),
                "Genetic algorithm": ga["policy"]}
        for name, pol in pols.items():
            r = sim.evaluate(pol, real)
            rows.append((T, name, r["mean_revenue"], r["mean_walks"], int(np.sum(pol))))
        # calibration check on this date: losses the model expected vs losses that happened
        expected = float(state.p_lost.sum())
        actual = real_lost(df, T)
        calib.append((T, expected, actual))
        note(f"  {T}: GA allowances {ga['policy'].tolist()}; held bookings expected to be lost "
             f"{expected:.0f}, actually lost {actual}")
    t = pd.DataFrame(rows, columns=["decision_date", "policy", "real_revenue", "real_walked_room_nights",
                                    "total_allowance"])
    t.to_csv(RESULTS / "e5_backtest.csv", index=False)
    pd.DataFrame(calib, columns=["decision_date", "expected_losses", "actual_losses"]).to_csv(
        RESULTS / "e5_calibration.csv", index=False)
    s = t.groupby("policy")[["real_revenue", "real_walked_room_nights"]].sum()
    for name, r in s.iterrows():
        note(f"  Total over {len(BACKTEST_DATES)} dates - {name}: revenue {r.real_revenue:,.0f}, "
             f"walked room-nights {r.real_walked_room_nights:.0f}")
    e, a = sum(c[1] for c in calib), sum(c[2] for c in calib)
    note(f"  Losses of held bookings over the {len(BACKTEST_DATES)} dates: expected {e:.0f}, "
         f"actual {a} ({e / a - 1:+.0%})")
    note("  Note: this replay cannot show walks - capacity is the highest occupancy in the data and")
    note("  only bookings the hotel really accepted are replayed - so it measures revenue only.")


def e6_sensitivity(df, snaps, best):
    note("E6 Sensitivity (real-coded GA, demo date)")
    T = sim.DEMO_DATE
    state, scen = setup(df, snaps, T)
    rows = []
    cases = ([("walk cost x rate", v, {"walk_cost": v}) for v in (1.5, 2.0, 3.0)]
             + [("risk cap", v, {"risk_cap": v}) for v in (0.02, 0.05, 0.10)]
             + [("capacity", v, {"cap": v}) for v in (221, 226, 231)])
    def row(factor, value, policy, ev, ev0, risk_cap):
        # also record the walk risk, so a case where even no overbooking breaks the cap is visible
        return (factor, value, int(policy.sum()), ev["mean_revenue"] - ev0["mean_revenue"], ev["mean_walks"],
                ev["p_walk"].max(), int((ev["p_walk"] > risk_cap).sum()), int((ev0["p_walk"] > risk_cap).sum()),
                str(policy.tolist()))

    for factor, value, kw in cases:
        r = opt.run_ga(scen, "real", best["real"][0], 100, 7, best["real"][1], best["real"][2], **kw)
        ev = sim.evaluate(r["policy"], scen, kw.get("cap", sim.CAPACITY), kw.get("walk_cost", sim.WALK_COST))
        ev0 = sim.evaluate(np.zeros(dp.HORIZON, int), scen, kw.get("cap", sim.CAPACITY), kw.get("walk_cost", sim.WALK_COST))
        rows.append(row(factor, value, r["policy"], ev, ev0, kw.get("risk_cap", sim.RISK_CAP)))
    for scale in (1.1, 1.2):
        sc = sim.draw_scenarios(state, 200, seed=1, demand_scale=scale)
        r = opt.run_ga(sc, "real", best["real"][0], 100, 7, best["real"][1], best["real"][2])
        ev, ev0 = sim.evaluate(r["policy"], sc), sim.evaluate(np.zeros(dp.HORIZON, int), sc)
        rows.append(row("demand x", scale, r["policy"], ev, ev0, sim.RISK_CAP))
    t = pd.DataFrame(rows, columns=["factor", "value", "total_allowance", "extra_revenue_vs_none",
                                    "mean_walked_room_nights", "max_night_walk_risk", "nights_over_risk_cap",
                                    "nights_over_risk_cap_no_overbooking", "allowances"])
    t.to_csv(RESULTS / "e6_sensitivity.csv", index=False)
    for _, r in t.iterrows():
        note(f"  {r.factor} = {r.value}: total allowance {r.total_allowance}, extra revenue "
             f"{r.extra_revenue_vs_none:+,.0f}, walks {r.mean_walked_room_nights:.2f}, "
             f"max risk {r.max_night_walk_risk:.1%}, nights over cap {r.nights_over_risk_cap} "
             f"(no overbooking: {r.nights_over_risk_cap_no_overbooking})")


def e7_adaptive(df, snaps, best):
    note("E7 Adaptive re-planning: one decision per day for 7 days")
    start = sim.DEMO_DATE
    rows = []
    for d in range(4 if QUICK else 7):
        T = start + pd.Timedelta(days=d)
        state, scen = setup(df, snaps, T)
        r = opt.run_ga(scen, "real", best["real"][0], 100, 11, best["real"][1], best["real"][2])
        for i, o in enumerate(r["policy"]):
            rows.append((T.date(), (T + pd.Timedelta(days=i + 1)).date(), int(o)))
    t = pd.DataFrame(rows, columns=["decision_date", "night", "allowance"])
    t.to_csv(RESULTS / "e7_adaptive.csv", index=False)
    grid = t.pivot(index="decision_date", columns="night", values="allowance")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    im = ax.imshow(grid.values, cmap="Blues", aspect="auto", vmin=0, vmax=max(4, np.nanmax(grid.values)))
    for (i, j), v in np.ndenumerate(grid.values):
        if not np.isnan(v):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(grid.shape[1]), [pd.Timestamp(c).strftime("%d %b") for c in grid.columns], rotation=90, fontsize=7)
    ax.set_yticks(range(grid.shape[0]), [pd.Timestamp(c).strftime("%d %b") for c in grid.index], fontsize=8)
    ax.set(xlabel="Night", ylabel="Decision date", title="Allowance chosen for each night, re-planned daily")
    fig.colorbar(im, ax=ax, label="Extra bookings allowed")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_e7_adaptive.png", dpi=150)
    note(f"  Saved the re-planning grid ({grid.shape[0]} decision dates)")


def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = dp.load_bookings()
    snaps = load_snapshots(df)
    note(f"Experiments {'(QUICK)' if QUICK else ''} - demo decision date {sim.DEMO_DATE.date()}")
    state, scen = setup(df, snaps, sim.DEMO_DATE)
    sim.evaluate(np.zeros(dp.HORIZON, int), scen)          # compile the kernel once

    best = e1_tuning(scen);                     note(f"  [{time.time() - t0:.0f} s]")
    ga_policy, budget = e2_binary_vs_real(scen, best); note(f"  [{time.time() - t0:.0f} s]")
    e3_baselines(scen, state, ga_policy, budget);      note(f"  [{time.time() - t0:.0f} s]")
    e4_nsga2(scen);                             note(f"  [{time.time() - t0:.0f} s]")
    e5_backtest(df, snaps, best);               note(f"  [{time.time() - t0:.0f} s]")
    e6_sensitivity(df, snaps, best);            note(f"  [{time.time() - t0:.0f} s]")
    e7_adaptive(df, snaps, best);               note(f"  [{time.time() - t0:.0f} s]")
    (RESULTS / ("summary_quick.txt" if QUICK else "summary.txt")).write_text("\n".join(SUMMARY) + "\n")
    print("Saved results/" + ("quick/summary_quick.txt" if QUICK else "summary.txt"))


if __name__ == "__main__":
    main()
