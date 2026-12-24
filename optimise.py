"""
Step 5 - The three GAs, built with pymoo (CM4607 Part A).

  * Binary-coded GA (week 2): 14 genes x 6 bits = 84 bits, each gene
    decoded to an allowance 0..63. Two-point crossover, bit-flip mutation.
  * Real-coded GA (week 3): 14 real genes in [0, 63], rounded when evaluated.
    SBX crossover, polynomial mutation.
  * NSGA-II (week 4): two objectives (max revenue, min walked guests) and a
    walk-risk constraint per night -> a Pareto front of trade-off policies.

The single-objective GAs maximise
    F(o) = mean revenue - penalty x (walk risk above the 5% cap, summed over nights)
           - EUR 1 x (sum of allowances)   <- tie-break: among policies with the same
                                              result, prefer the smaller allowances
pymoo always minimises, so it is given -F(o).

Selection is a tournament of size 3; survival keeps the best of parents and
children together, so the best policy is never lost (elitism).

Also here: the baseline policies used in experiment E3.

Run:  python optimise.py   -> one run of each GA on the demo date
"""

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import BinaryRandomSampling, FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize

import data_prep as dp
import simulator as sim

BITS = 6
BIT_WEIGHTS = 2 ** np.arange(BITS - 1, -1, -1)       # [32, 16, 8, 4, 2, 1]


# --------------------------------------------------------------------------
# Problem
# --------------------------------------------------------------------------
class OverbookingProblem(Problem):
    """One pymoo problem for all three algorithms."""

    def __init__(self, scen, encoding="real", n_obj=1, cap=sim.CAPACITY,
                 walk_cost=sim.WALK_COST, risk_cap=sim.RISK_CAP, horizon=dp.HORIZON):
        self.scen, self.encoding = scen, encoding
        self.cap, self.walk_cost, self.risk_cap, self.horizon = cap, walk_cost, risk_cap, horizon
        self.n_evals = 0
        if encoding == "binary":
            super().__init__(n_var=horizon * BITS, n_obj=n_obj, xl=0, xu=1, vtype=bool,
                             n_ieq_constr=horizon if n_obj == 2 else 0)
        else:
            super().__init__(n_var=horizon, n_obj=n_obj, xl=0.0, xu=float(sim.MAX_ALLOWANCE),
                             n_ieq_constr=horizon if n_obj == 2 else 0)

    def decode(self, x):
        """Chromosome -> 14 whole-number allowances."""
        if self.encoding == "binary":
            return np.asarray(x, dtype=int).reshape(self.horizon, BITS) @ BIT_WEIGHTS
        return np.rint(np.asarray(x, dtype=float)).astype(int)

    def _evaluate(self, X, out, *args, **kwargs):
        F, G = [], []
        for x in X:
            policy = self.decode(x)
            r = sim.evaluate(policy, self.scen, self.cap, self.walk_cost)
            self.n_evals += 1
            tie = sim.TIE_BREAK * policy.sum()      # prefer smaller allowances when equal
            if self.n_obj == 1:
                over = np.maximum(0.0, r["p_walk"] - self.risk_cap).sum()
                F.append(-(r["mean_revenue"] - sim.PENALTY * over - tie))
            else:
                F.append([-(r["mean_revenue"] - tie), r["mean_walks"]])
                G.append(r["p_walk"] - self.risk_cap)
        out["F"] = np.array(F)
        if self.n_obj == 2:
            out["G"] = np.array(G)


# --------------------------------------------------------------------------
# Algorithms
# --------------------------------------------------------------------------
def _tournament_best(pop, P, **kwargs):
    """Tournament of any size: the feasible (then fitter) individual wins."""
    cv = pop.get("CV")[:, 0] if pop.get("CV") is not None else np.zeros(len(pop))
    f = pop.get("F")[:, 0]
    winners = np.empty(P.shape[0], dtype=int)
    for i, group in enumerate(P):
        winners[i] = group[np.lexsort((f[group], cv[group]))[0]]
    return winners


def make_algorithm(kind, pop_size=80, pc=0.9, pm_scale=1.0, eta_c=15, eta_m=20):
    """kind: 'binary', 'real' or 'nsga2'. pm_scale x (1/L) is the per-gene mutation rate."""
    select = TournamentSelection(func_comp=_tournament_best, pressure=3)
    if kind == "binary":
        L = dp.HORIZON * BITS
        return GA(pop_size=pop_size, sampling=BinaryRandomSampling(), selection=select,
                  crossover=TwoPointCrossover(prob=pc),
                  mutation=BitflipMutation(prob=1.0, prob_var=min(1.0, pm_scale / L)),
                  eliminate_duplicates=True)
    L = dp.HORIZON
    if kind == "real":
        return GA(pop_size=pop_size, sampling=FloatRandomSampling(), selection=select,
                  crossover=SBX(prob=pc, eta=eta_c),
                  mutation=PM(prob=1.0, prob_var=min(1.0, pm_scale / L), eta=eta_m),
                  eliminate_duplicates=True)
    if kind == "nsga2":
        return NSGA2(pop_size=pop_size, sampling=FloatRandomSampling(),
                     crossover=SBX(prob=pc, eta=eta_c),
                     mutation=PM(prob=1.0, prob_var=min(1.0, pm_scale / L), eta=eta_m),
                     eliminate_duplicates=True)
    raise ValueError(kind)


class BestTracker(Callback):
    """Records the best fitness F(o) after every generation (for convergence plots)."""

    def __init__(self):
        super().__init__()
        self.best = []

    def notify(self, algorithm):
        self.best.append(-algorithm.opt.get("F")[:, 0].min())


def run_ga(scen, kind="real", pop_size=80, n_gen=100, seed=0, pc=0.9, pm_scale=1.0, **problem_kw):
    """One independent GA run. Returns the best policy and the convergence curve."""
    problem = OverbookingProblem(scen, "binary" if kind == "binary" else "real", 1, **problem_kw)
    tracker = BestTracker()
    res = minimize(problem, make_algorithm(kind, pop_size, pc, pm_scale), ("n_gen", n_gen),
                   seed=seed, callback=tracker, verbose=False)
    policy = problem.decode(res.X)
    return {"policy": policy, "fitness": -float(res.F[0]), "curve": np.array(tracker.best),
            "n_evals": problem.n_evals}


def run_nsga2(scen, pop_size=100, n_gen=150, seed=0, **problem_kw):
    """One NSGA-II run. Returns the Pareto-optimal policies and their objectives.

    The random starting population is seeded with one known-feasible policy
    (no overbooking), so the search starts from at least one point that meets
    the walk-risk cap. Without it, short runs can end with no feasible policy.
    """
    problem = OverbookingProblem(scen, "real", 2, **problem_kw)
    rng = np.random.default_rng(seed)
    X0 = rng.uniform(0, sim.MAX_ALLOWANCE, (pop_size, dp.HORIZON))
    X0[0] = 0.0
    algorithm = NSGA2(pop_size=pop_size, sampling=X0, crossover=SBX(prob=0.9, eta=15),
                      mutation=PM(prob=1.0, prob_var=1.0 / dp.HORIZON, eta=20),
                      eliminate_duplicates=True)
    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)
    if res.X is None:                      # no feasible policy found
        return {"policies": np.zeros((0, dp.HORIZON), int), "revenue": np.array([]), "walks": np.array([])}
    X = np.atleast_2d(res.X)
    F = np.atleast_2d(res.F)
    policies = np.array([problem.decode(x) for x in X])
    keep = np.unique(policies, axis=0, return_index=True)[1]   # same rounded policy -> one point
    order = np.argsort(F[keep, 1])
    idx = keep[order]
    return {"policies": policies[idx], "revenue": -F[idx, 0], "walks": F[idx, 1]}


def knee_point(revenue, walks):
    """The front point farthest from the line joining its two ends (a balanced choice)."""
    if len(revenue) < 3:
        return int(np.argmax(revenue))
    r = (revenue - revenue.min()) / (np.ptp(revenue) or 1)
    w = (walks - walks.min()) / (np.ptp(walks) or 1)
    dx, dy = w[-1] - w[0], r[-1] - r[0]
    d = np.abs(dx * (r - r[0]) - dy * (w - w[0])) / (np.hypot(dx, dy) or 1)
    return int(np.argmax(d))


# --------------------------------------------------------------------------
# Baselines (experiment E3)
# --------------------------------------------------------------------------
def baseline_policies(scen, risk_cap=sim.RISK_CAP, cap=sim.CAPACITY, walk_cost=sim.WALK_COST):
    H = scen.horizon
    out = {"No overbooking": np.zeros(H, int)}
    # best single allowance that keeps every night within the risk cap
    best_o, best_rev = 0, -np.inf
    for o in range(sim.MAX_ALLOWANCE + 1):
        r = sim.evaluate(np.full(H, o), scen, cap, walk_cost)
        if r["p_walk"].max() <= risk_cap and r["mean_revenue"] > best_rev:
            best_o, best_rev = o, r["mean_revenue"]
    out[f"Best single allowance within risk cap ({best_o})"] = np.full(H, best_o)
    # newsvendor rule, one night at a time (critical fractile). One more booking on a night
    # either fills a room left empty by a late loss (gain: the rate r) or, if there was no
    # such loss, causes a walk (the walked guest pays nothing and gets walk_cost x r, so the
    # net loss is walk_cost x r). Overbook while P(late losses < x) <= r / (r + walk_cost x r):
    #   critical ratio = 1 / (1 + walk cost) = 1/3, i.e. the 33rd percentile of late losses.
    late_losses = scen.base_by_day[:, -1, :] - scen.base_show
    ratio = 1.0 / (1.0 + walk_cost)
    out["Per-night newsvendor rule"] = np.floor(np.quantile(late_losses, ratio, axis=0)).astype(int)
    return out


def random_search(scen, n_evals, seed=0, **kw):
    """Same evaluation budget as the GA, policies drawn at random."""
    rng = np.random.default_rng(seed)
    best, best_f = None, -np.inf
    for _ in range(n_evals):
        pol = rng.integers(0, sim.MAX_ALLOWANCE + 1, dp.HORIZON)
        f, _ = sim.fitness(pol, scen, **kw)
        if f > best_f:
            best, best_f = pol, f
    return best, best_f


def main():
    import time
    df = dp.load_bookings()
    cm, dmod = sim.prepare_models(df, sim.DEMO_DATE)
    state = sim.build_state(df, sim.DEMO_DATE, cm, dmod)
    scen = sim.draw_scenarios(state, 200, seed=1)
    for kind in ("binary", "real"):
        t0 = time.time()
        r = run_ga(scen, kind, seed=1)
        ev = sim.evaluate(r["policy"], scen)
        print(f"{kind:6s} GA: fitness {r['fitness']:,.0f}  policy {r['policy'].tolist()}  "
              f"walks {ev['mean_walks']:.2f}  max risk {ev['p_walk'].max():.1%}  "
              f"({r['n_evals']} evaluations, {time.time() - t0:.1f} s)")
    t0 = time.time()
    front = run_nsga2(scen, seed=1)
    print(f"NSGA-II: {len(front['revenue'])} Pareto policies, revenue "
          f"{front['revenue'].min():,.0f}-{front['revenue'].max():,.0f}, walks "
          f"{front['walks'].min():.2f}-{front['walks'].max():.2f} ({time.time() - t0:.1f} s)")
    for name, pol in baseline_policies(scen).items():
        f, ev = sim.fitness(pol, scen)
        print(f"Baseline {name}: fitness {f:,.0f}, walks {ev['mean_walks']:.2f}, policy {pol.tolist()}")


if __name__ == "__main__":
    main()
