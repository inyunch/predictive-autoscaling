"""Assemble the CMSE 831 final-project notebook from src/ and the report text.

The notebook is self-contained: every function from src/ is pasted into code cells
(local imports removed), so the instructor can read and run all code in one place.

    python submission/make_notebook.py          # writes submission/CMSE831_FinalProject.ipynb
Then execute it from the repository root (needs data/series.npz, committed).
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = Path(__file__).resolve().parent / "CMSE831_FinalProject.ipynb"

LOCAL = "model|capacity|simulate|plotstyle|optimizers"


def clean(src: str, main_name: str | None = None) -> str:
    src = re.sub(r"^from __future__ import annotations\n", "", src, flags=re.M)
    src = re.sub(rf"^from ({LOCAL}) import \([^)]*\)\n", "", src, flags=re.M | re.S)
    src = re.sub(rf"^from ({LOCAL}) import .*\n", "", src, flags=re.M)
    src = re.sub(r"^import optimizers as O\n", "", src, flags=re.M)
    src = re.sub(r"\bO\.", "", src)
    src = re.sub(r"^matplotlib\.use\(\"Agg\"\)\n", "", src, flags=re.M)
    src = re.sub(r"^ROOT = Path\(__file__\)\.resolve\(\)\.parents\[1\]\n", "", src, flags=re.M)
    src = re.sub(r"^RES = ROOT / \"results\"\n", "RES = OUT   # notebook writes its own copies of all results\n",
                 src, flags=re.M)
    src = re.sub(r"\nif __name__ == \"__main__\":\n(    .*\n?)*", "\n", src)
    if main_name:
        src = re.sub(r"^def main\(", f"def {main_name}(", src, flags=re.M)
    return src.strip() + "\n"


def split_top_level(src: str) -> list[str]:
    """Split a module into cells: header (docstring, imports, constants), then one cell per def/class."""
    lines = src.splitlines(keepends=True)
    starts = [0]
    for i, ln in enumerate(lines):
        if re.match(r"(def |class |@)", ln) and i > 0 and not re.match(r"@", lines[i - 1]):
            j = i
            while j > 0 and lines[j - 1].startswith("#"):
                j -= 1
            if j > starts[-1]:
                starts.append(j)
    starts.append(len(lines))
    cells = ["".join(lines[a:b]).strip() for a, b in zip(starts, starts[1:])]
    return [c for c in cells if c]


nb = nbf.v4.new_notebook()
C = nb.cells


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


def module(name, main_name=None):
    for cell in split_top_level(clean((SRC / f"{name}.py").read_text(), main_name)):
        code(cell)


# --------------------------------------------------------------------------- header
md("""
# CMSE 831 Final Project
### &#9989; Yun Chen
#### &#9989; December 2026
""")
md("# Predictive Autoscaling with Classical Optimization")
md("""
**At a glance.** I forecast real serverless traffic (Azure Functions 2019 trace) 20 minutes
ahead with a Poisson regression, fit it with seven optimizers implemented from scratch,
derive the optimal budgeted capacity allocation from the KKT conditions, and replay
held-out traffic to compare predictive against reactive autoscaling.

| Question | Answer (details in Results) |
|---|---|
| RQ1: which optimizer fits the forecast model best? | **Newton**, 2–9 iterations (< 1.1 ms) on all 10 apps; first-order iteration counts track log κ(H) (r = 0.91–0.99); the textbook step 1/λ_max(H(w₀)) **diverged on 2 of 10 apps** |
| RQ2: optimal allocation under a budget? | KKT ⇒ **equal-quantile rule** c nₜ = μₜ + z σₜ; bisection on λ matches SLSQP to ≤ 1.3·10⁻⁸ and is 10–300× faster on a full day |
| RQ3: predictive vs reactive? | Periodic apps: **≈ 20 % cheaper at equal overload**, stable for K = 5–50. Bursty apps: **no reliable edge** (up to 38–88 % more cost after level shifts); a hybrid caps the loss at 4–11 % |

Code: all functions are in this notebook. The same code, with unit tests, is in the
project repository (`src/`, `tests/`); see References.
""")

# --------------------------------------------------------------------------- background
md("## Background and Motivation")
md("""
A cloud service has to decide, every few minutes, how many instances (servers, containers)
to run. Too few and requests queue or fail (**overload**); too many and money is wasted.
The common **reactive** autoscaler (e.g. target tracking) adds instances once observed load
crosses a threshold. Because a new instance needs several minutes to boot and warm up, a
reactive scaler is always one start-up time behind the traffic: it either overloads during
the ramp or keeps a large idle headroom all day. **Predictive** autoscalers (AWS Predictive
Scaling, Azure predictive autoscale, GCP predictive autoscaling) forecast the load and
provision ahead of time.

This project builds a small predictive autoscaler end to end on real serverless traffic and
uses it as a vehicle for the optimization methods of the course.

**Research questions**

* **RQ1 (unconstrained optimization).** How do GD with fixed step, GD with a Wolfe line search,
  heavy-ball momentum, Nesterov, nonlinear CG, Newton and BFGS compare when fitting the
  forecasting model (iterations, wall time, robustness), and how does this relate to the
  condition number of the Hessian?
* **RQ2 (constrained optimization).** Given a budget, what is the optimal allocation of
  instances over time, and what do the KKT conditions say about it?
* **RQ3 (application).** Does predictive autoscaling beat reactive autoscaling on cost vs.
  overload, and does that depend on whether the workload is periodic or bursty?

**Hypotheses.** H1: Newton converges in a handful of iterations (the problem is convex with
d = 10); first-order methods slow down as cond(H) grows. H3: predictive scaling wins on
periodic applications and loses its edge on bursty ones.

**Course mapping.**

| Course topic | Where it is used |
|---|---|
| Convexity | Convexity of the Poisson loss and of the allocation problem |
| Finite differences, root finding | Gradient/Hessian check; bisection for λ and Newton for Φ⁻¹ |
| GD, step bound 1/L, Wolfe conditions | Fixed-step GD, the 1/L pitfall, strong-Wolfe line search |
| Momentum, Nesterov | Heavy-ball and Nesterov acceleration |
| Nonlinear CG | Polak–Ribière+ with restarts |
| Newton, BFGS | Newton with Armijo backtracking, BFGS with NW eq. 6.20 scaling |
| Lagrange multipliers, KKT | Budgeted allocation, equal-quantile rule |

All optimizers are implemented from scratch in NumPy; SciPy is used only to cross-check answers.
""")

# --------------------------------------------------------------------------- methodology
md("## Methodology")
md("""
### Setup

The notebook expects to run inside the project folder, where `data/series.npz` (the 10
selected 10-minute series, 1.3 MB) is committed. All results this notebook produces are written to
`notebook_outputs/` and shown in the Results section.
""")
code("""
import argparse
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.optimize import minimize
from IPython.display import Image, display, Markdown

# project root = first folder (cwd or a parent) that contains data/series.npz
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "series.npz").exists())
OUT = ROOT / "notebook_outputs"
OUT.mkdir(exist_ok=True)
pd.set_option("display.precision", 4)
print("project root:", ROOT)
""")
code(clean((SRC / "plotstyle.py").read_text()))

md("""
### 1. Data

**Source.** Azure Functions 2019 trace (Shahrad et al., 2020; CC BY 4.0): per-minute invocation
counts for every function over 14 days. Functions are summed per application.

**Selection.** Apps with mean ≥ 50 invocations/min on day 1: **623**; of these, present in all 14
daily files: **565**. Each app is aggregated to 10-minute bins (2016 points) and classified by

* acf = autocorrelation of the 10-minute series at lag 144 (one day),
* burstiness = p99 / mean of the per-minute series.

| class | rule | apps |
|---|---|---|
| periodic | acf > 0.8, p99/mean < 3, mean > 100/min | 31 |
| bursty | \\|acf\\| < 0.15, p99/mean > 8, mean > 100/min | 17 |

The top 5 periodic apps (highest acf) and the top 5 bursty apps (highest p99/mean) are kept and
named P1–P5 and B1–B5. **Split:** days 0–1 only provide lags; training = days 2–9 (1152
intervals), test = days 10–13 (576 intervals).

The cells below contain the data-preparation code. It needs the raw trace (≈ 2 GB extracted,
download with `make data` in the repository), so by default the notebook loads the committed
result `data/series.npz` instead of re-running it.
""")
module("prepare_data", main_name="prepare_data_main")
code("""
REBUILD_DATA = False          # True: re-run the selection from the raw trace in data/raw/
if REBUILD_DATA:
    prepare_data_main()
sel = pd.read_csv(ROOT / "results" / "selected_apps.csv")
sel
""")
md("""
### 2. Forecasting model

**Model.** The decision lead time is H = 2 intervals (20 minutes, roughly instance start-up).
The count in interval t is forecast from information available at t − 2:

x_t = [1, log1p(y_{t−2}), log1p(y_{t−3}), log1p(y_{t−4}), log1p(y_{t−144}), log1p(y_{t−288}),
sin/cos(2πh/24), sin/cos(4πh/24)],

with non-intercept columns standardized using training statistics and the target divided by its
training mean (so w = 0 predicts the mean, a well-scaled start). The model is Poisson regression
with log link, fitted by minimizing

$$f(w) = \\frac1n \\sum_i \\left[e^{x_i^\\top w} - y_i x_i^\\top w\\right] + \\frac{\\lambda}{2}\\|w_{1:}\\|^2,\\qquad \\lambda = 10^{-3}$$

$$\\nabla f(w) = X^\\top(\\mu - y)/n + \\lambda P w,\\qquad \\nabla^2 f(w) = X^\\top \\mathrm{diag}(\\mu) X / n + \\lambda P,$$

where μ = exp(Xw) and P = diag(0, 1, …, 1) (intercept not penalized).

**Convexity.** For each i, z ↦ eᶻ is convex and w ↦ xᵢᵀw is affine, so exp(xᵢᵀw) is convex;
−yᵢxᵢᵀw is affine and (λ/2)wᵀPw is convex since P ⪰ 0. Directly from the Hessian, for any v,
vᵀ∇²f(w)v = (1/n) Σᵢ μᵢ (xᵢᵀv)² + λ Σ_{j≥1} v_j² ≥ 0 because μᵢ > 0. If X has full column
rank, ∇²f ≻ 0: f is strictly convex and ∇f = 0 characterizes the unique global minimizer. ∎

**But f is not L-smooth globally:** λ_max(∇²f(w)) grows like max_i exp(xᵢᵀw), which is
unbounded. The guarantee "GD with α ≤ 1/L converges" only holds with L the maximal curvature on
the sublevel set, which matters for RQ1.

**Uncertainty.** For the capacity problem a predictive distribution is needed. I use a
quasi-Poisson model, Var(D_t) = φ μ_t, with φ estimated from the training Pearson residuals,
φ = Σ (y − μ)²/μ / (n − d), and the Gaussian approximation D_t ~ N(μ_t, φ μ_t).
""")
module("model")
md("""
**Gradient check (finite differences).** The analytic gradient and Hessian are compared with
central differences at a random point, on one periodic and one bursty app.
""")
code("""
rng = np.random.default_rng(0)
s = load_series()
for k in (0, 5):                                   # P1 and B1
    ds = build_dataset(s["series"][k])
    prob = PoissonLoss(ds.X_train, ds.y_train)
    w = rng.normal(scale=0.2, size=prob.d)
    h = 1e-6
    E = np.eye(prob.d)
    g_fd = np.array([(prob.f(w + h * e) - prob.f(w - h * e)) / (2 * h) for e in E])
    H_fd = np.array([(prob.grad(w + h * e) - prob.grad(w - h * e)) / (2 * h) for e in E])
    rel_g = np.linalg.norm(g_fd - prob.grad(w)) / np.linalg.norm(prob.grad(w))
    rel_H = np.linalg.norm(H_fd - prob.hess(w)) / np.linalg.norm(prob.hess(w))
    print(f"{s['names'][k]}: relative error gradient {rel_g:.1e}, Hessian {rel_H:.1e}")
""")

md("""
### 3. RQ1: seven optimizers, implemented from scratch

Same start w₀ = 0 for every method; stop when ‖∇f‖ < 10⁻⁶ or after 5000 iterations; non-finite
iterates are flagged as diverged.

| method | details |
|---|---|
| GD (fixed) | α = 1/L, L = max(λ_max(H(w₀)), λ_max(H(w*))) |
| GD + Wolfe | steepest descent, strong Wolfe (c₁ = 10⁻⁴, c₂ = 0.9), Nocedal & Wright Alg. 3.5/3.6 with cubic interpolation |
| Momentum | heavy ball, v ← βv − α∇f, α = 1/L, β = 0.9 |
| Nesterov | y = w_k + β(w_k − w_{k−1}), w_{k+1} = y − α∇f(y), α = 1/L, β = 0.9 |
| NCG | Polak–Ribière+, strong Wolfe c₂ = 0.1, restart every d iterations or on non-descent |
| Newton | Cholesky solve, Armijo backtracking (ρ = 0.5) |
| BFGS | inverse-Hessian update, strong Wolfe c₂ = 0.9, H₀ = (sᵀy/yᵀy) I after the first step (NW eq. 6.20) |

The reference f* comes from Newton run to ‖∇f‖ < 10⁻¹² and is cross-checked against SciPy's BFGS.
In addition, GD is run with the textbook step α = 1/λ_max(H(w₀)) to test the 1/L bound.
""")
module("optimizers")
md("**Experiment (Part 1).** Runs all methods on the 10 apps, records iterations, time and "
   "conditioning, and produces the 20-minute-ahead forecasts (μ_t, σ_t) used by Parts 2 and 3.")
module("part1_optimizers", main_name="part1_main")
code("part1_main()\nplt.close('all')")

md("""
### 4. RQ2: budgeted capacity allocation via KKT

Let D_t ~ N(μ_t, σ_t²) be the forecast demand in interval t, c the requests one instance serves
per interval, p the price per instance-interval and B the budget:

$$\\min_n\\; F(n) = \\sum_t \\mathbb E[(D_t - c\\,n_t)^+] \\quad\\text{s.t.}\\quad p\\sum_t n_t = B,\\; n_t \\ge n_{\\min}.$$

E[(D − x)⁺] = σφ(z) + (μ − x)(1 − Φ(z)), z = (x − μ)/σ. Its second derivative in x is the density
f_t(x) ≥ 0, so each term is convex; the constraints are linear and Slater's condition holds when
B > pT n_min, so the KKT conditions are necessary and sufficient.

**KKT.** Lagrangian L(n, λ, ν) = Σ_t E[(D_t − c n_t)⁺] + λ(p Σ_t n_t − B) − Σ_t ν_t (n_t − n_min).

* Stationarity: −c (1 − F_t(c n_t)) + λp − ν_t = 0
* Primal feasibility: p Σ n_t = B, n_t ≥ n_min; dual feasibility ν_t ≥ 0
* Complementary slackness: ν_t (n_t − n_min) = 0

For n_t > n_min: **c (1 − F_t(c n_t)) = λp ⇒ c n_t = μ_t + σ_t z, z = Φ⁻¹(1 − λp/c).**
Every interval gets the same marginal overload reduction per dollar, i.e. the same quantile z of its
own forecast; λ is the shadow price of the budget.

**Algorithm.** n_t(λ) = max(n_min, (μ_t + σ_t z(λ))/c) is non-increasing in λ, so spend S(λ) = B has a
unique root in [0, c/p], found by **bisection**; Φ⁻¹ is computed by safeguarded **Newton** on
Φ(z) − q. SciPy's SLSQP solves the same problem as a cross-check.

Set-up: test day 10 (T = 144) and the first 4 hours (T = 24), c such that mean forecast demand needs
K = 10 instances, p = 1, n_min = 1.
""")
module("capacity")
module("part2_capacity", main_name="part2_main")
code("part2_main()\nplt.close('all')")

md("""
### 5. RQ3: replay of held-out traffic

Real traffic of test days 10–13 (576 intervals) is replayed. Both policies decide n_t at t − 2
(20 minutes ahead):

* **Reactive** (target tracking): n_t = ⌈y_{t−2} / (c u)⌉, target utilization u ∈ [0.4, 0.95];
* **Predictive** (KKT form): n_t = ⌈(μ_t + σ_t z)/c⌉, z ∈ [−1, 3] (extended to z ≤ 6), both with n_t ≥ 1;
* **Hybrid** (extension): max(predictive, reactive with u = 0.9), the rule AWS uses when both kinds of
  policy are active.

Metrics: cost = Σ n_t (relative to perfect foresight Σ⌈y_t/c⌉) and overload = Σ max(y_t − c n_t, 0) / Σ y_t.
Capacity c is chosen from **training** data so that mean demand needs K ∈ {5, 10, 20, 50} instances.
Each reactive operating point (u ∈ {0.6, 0.7, 0.8}) is compared with the predictive frontier by
(a) the cost the predictive policy needs to reach the same overload (saving = 1 − C_pred/C_react), and
(b) Pareto dominance (some z with lower-or-equal cost *and* overload).
""")
module("simulate")
module("part3_simulation", main_name="part3_main")
code("part3_main()\nplt.close('all')")

# --------------------------------------------------------------------------- results
md("## Results")
code("""
def show(name, width=900):
    display(Image(filename=str(OUT / name), width=width))
""")
md("### Forecast accuracy on the test days")
code("""
acc = pd.read_csv(OUT / "part1_forecast_accuracy.csv")
acc[["app", "cls", "wape_model", "wape_naive", "phi"]].set_index("app").T
""")
code('show("part1_forecast.png")')
md("""
WAPE = Σ|y − ŷ| / Σy; the naive forecast is "same time yesterday". Periodic apps are forecast to
2–5 % (naive 3–16 %). Bursty apps are poorly forecast (WAPE up to 194 %): bursts are not
predictable from lagged counts. B4 is "bursty" at the minute scale but smooth in 10-minute bins
and is forecast well.
""")

md("### RQ1: optimizer comparison")
code("""
bench = pd.read_csv(OUT / "part1_benchmark.csv")
cond = pd.read_csv(OUT / "part1_conditioning.csv").set_index("app")
order = ["GD (fixed)", "GD + Wolfe", "Momentum", "Nesterov", "NCG (PR+)", "Newton", "BFGS"]
iters = bench.pivot(index="app", columns="method", values="iters")[order].loc[cond.index]
iters.insert(0, "cond(H*)", cond["cond_Hstar"].round(0).astype(int))
display(Markdown("**Iterations to ‖∇f‖ < 1e-6** (5000 = not converged)"))
display(iters)
r = {m: np.corrcoef(np.log(cond["cond_Hstar"]), np.log(iters[m]))[0, 1] for m in order}
display(Markdown("**Correlation of log iterations with log cond(H\\*)**"))
display(pd.Series(r).round(2).to_frame("r").T)
""")
code("""
display(Markdown("**Median wall time (ms) per class** (timings vary by machine)"))
display(bench.pivot_table(index="method", columns="cls", values="time_ms", aggfunc="median").loc[order].round(2))
display(Markdown("**The textbook step α = 1/λ_max(H(w₀))**"))
cond[["cls", "L0", "L_star", "gd_1_over_L0_iters", "gd_1_over_L0_converged", "gd_1_over_L0_diverged", "f_star_gap"]]
""")
code('show("part1_convergence.png")')
md("""
**Findings.**

1. **Newton converges in 2–9 iterations on every app** (< 1.1 ms), with the quadratic tail visible in the
   figure. With d = 10, forming XᵀDX costs about as much as a few gradients, so it is also the
   fastest in wall time. **H1 is confirmed.**
2. **First-order iterations track the condition number.** Correlation of log iterations with
   log κ(H*): GD 0.96, GD + Wolfe 0.99, NCG 0.92, Nesterov 0.91, BFGS 0.91 (momentum 0.81). On every app,
   Newton < NCG ≈ BFGS < the other four. Accelerated methods win on the periodic apps
   (κ = 170–1460), as theory predicts (GD ~ κ, accelerated ~ √κ).
3. **Fixed β = 0.9 hurts on well-conditioned problems**: on B4 (κ = 3) momentum needs 179
   iterations versus 18 for plain GD (the optimal heavy-ball β ≈ 0.07).
4. **The step-size pitfall.** α = 1/λ_max(H(w₀)) **diverged on B2 and B5** and did not converge on B1.
   For bursty apps the curvature at the optimum is 3–5× larger than at the start, so the step
   exceeds the stability limit 2/λ_max near the solution. Every method with a line search converged.
""")

md("### RQ2: budgeted allocation")
code("""
kkt = pd.read_csv(OUT / "part2_kkt_vs_slsqp.csv")
kkt[["app", "T", "z", "lam", "bisect_iters", "rel_gap", "max_abs_dn", "slsqp_success",
     "time_kkt_ms", "time_slsqp_ms", "n_at_min", "kkt_stationarity"]]
""")
code('show("part2_allocation.png")\nshow("part2_frontier.png")')
md("""
**Findings.**

* KKT/bisection and SLSQP agree: relative objective gap between about −1.3·10⁻⁸ and 10⁻¹⁰ (the KKT
  solution is never worse), max |Δn_t| ≈ 10⁻⁶ instances, and the KKT residuals are ≈ 10⁻⁸.
  SLSQP reports `success = False` on several instances while landing on the same solution, so the KKT
  residual check is the more reliable certificate.
* Bisection takes 34 iterations and a few milliseconds; on the full day it is **10–300× faster** than SLSQP.
* For P1 the optimal allocation follows the demand curve (z ≈ 1.26). A **uniform allocation with the
  same budget has 20–70× more expected overload** on periodic apps; allocating proportionally to μ is
  almost as good as optimal, as the KKT form predicts (c n_t ≈ μ_t(1 + z√(φ/μ_t))).
* For bursty apps (σ_t ≫ μ_t) the budget only allows z ≈ 0.01, and the expected overload exceeds 100 %
  of Σμ: the Gaussian quasi-Poisson approximation is inadequate for bursty traffic.
""")

md("### RQ3: predictive vs reactive on held-out days")
code('show("part3_frontiers.png", width=1000)')
code("""
eq = pd.read_csv(OUT / "part3_equal_cost.csv")
display(Markdown("**K = 10, reactive u = 0.7**: predictive cost saving at equal overload"))
display(eq[(eq.K == 10) & (eq.u == 0.7)][["app", "reactive_overload", "cost_saving",
                                           "predictive_dominates", "hybrid_cost_saving"]].round(3))
summ = pd.read_csv(OUT / "part3_summary.csv")
display(Markdown("**Sensitivity over K** (15 comparisons per class)"))
display(summ.sort_values(["cls", "K"]).round(3))
""")
code('show("part3_timeseries.png")')
md("""
**Findings.**

* **Periodic apps:** predictive scaling dominates reactive in 12–13 of 15 comparisons and saves a
  **median 18–20 % of instance cost at equal overload**, stable across K = 5–50. The reactive policy
  at u = 0.7 carries ~40 % headroom all day because it lags the ramp; the predictive policy tracks it.
* **Bursty apps:** no reliable edge. On B1 and B3 predictive "wins" only against a reactive policy that
  misses 86–93 % of requests (bursts are shorter than the 20-minute lead time). On **B2 and B5
  predictive needs 38–88 % more instances** (up to 2.8× at K = 50): both apps dropped to 9–26 % of their
  training level on the test days, and the model stays anchored to the old level.
* **Hybrid:** max(predictive, reactive u = 0.9) dominates reactive in 12–13/15 bursty comparisons, caps
  the worst bursty penalty at **4–11 %** (instead of 61–177 %), and keeps a 15–19 % median saving on
  periodic apps.
""")

# --------------------------------------------------------------------------- discussion
md("## Discussion and Conclusion")
md("""
**Quantitative answers.**

* **RQ1.** Newton is the method of choice for this small convex GLM: 2–9 iterations and < 1.1 ms on every
  app. BFGS and NCG need 8–146 iterations; fixed-step first-order methods need hundreds to thousands and
  their iteration counts track log κ(H) (r = 0.91–0.99). The textbook step 1/λ_max(H(w₀)) diverged on
  2/10 apps because the Poisson loss is not globally L-smooth.
* **RQ2.** The optimal budgeted allocation provisions every interval at the same quantile of its forecast,
  c nₜ = μₜ + zσₜ, with λ the shadow price of the budget. Bisection on λ matches SLSQP (≤ 1.3·10⁻⁸ relative
  gap), is 10–300× faster on a full day, and gives 20–70× less expected overload than a flat allocation on
  periodic apps.
* **RQ3.** On periodic workloads predictive scaling saves ≈ 20 % of cost at equal overload, independent of
  K. On bursty workloads it has no reliable edge and loses 38–88 % after level shifts; combining it with a
  reactive safety net (hybrid) keeps most of the gain and bounds the loss at 4–11 %. **H3 is confirmed.**

**What I learned.** Curvature in GLMs with an exponential link is data- and iterate-dependent, so a fixed
step needs a bound valid on the whole sublevel set, which is rarely known; line searches, trust regions or
Newton's affine invariance avoid the problem. The KKT conditions turned a 144-dimensional constrained
problem into one scalar root-finding problem with a clear economic meaning.

**Obstacles.** (i) The textbook step size diverged on two apps; the finite-difference check confirmed
the gradient, and comparing λ_max(H) at w₀ and w* explained the divergence. (ii) Φ⁻¹ by Newton lost
accuracy in the far tails; a step-size stopping rule plus symmetry fixed it. (iii) The first budget
setting (1.2× mean need) made the allocation problem uninformative, so I tightened it to 1.05×.
(iv) For periodic apps the predictive frontier did not reach the reactive policy's cost range, so I
extended z to 6 and compared at equal overload and by Pareto dominance instead of only at equal cost.

**What I would do differently.** Use a forecast distribution that fits bursty traffic (negative binomial,
zero-inflated, or quantile regression of the errors); retrain daily on a shorter window to follow level
shifts; and model per-instance capacity from latency targets instead of a fixed c.

**Limitations.** Fixed capacity per instance (checked for K = 5–50); Gaussian approximation; 10-minute
aggregation (minute-level spikes and queueing are not modelled); 2019 data, 10 apps and 4 test days;
instant start-up after the 20-minute lead and free scale-in.
""")
md("""
### References

1. M. Shahrad et al. "Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a
   Large Cloud Provider." USENIX ATC 2020. Dataset: Azure Public Dataset, AzureFunctionsDataset2019
   (CC BY 4.0), https://github.com/Azure/AzurePublicDataset
2. J. Nocedal, S. J. Wright. *Numerical Optimization*, 2nd ed. Springer, 2006.
3. S. Boyd, L. Vandenberghe. *Convex Optimization*. Cambridge University Press, 2004.
4. P. McCullagh, J. A. Nelder. *Generalized Linear Models*, 2nd ed. Chapman & Hall, 1989.
5. Amazon Web Services. "Predictive scaling for Amazon EC2 Auto Scaling." Amazon EC2 Auto Scaling User Guide.
6. NumPy, pandas, SciPy and Matplotlib (SciPy used only for cross-checks).
7. **Use of generative AI.** This project was developed with substantial help from Claude (Anthropic),
   an AI assistant, used through Claude Code. I defined the project: the research questions, the
   data set, the methods to compare (the seven optimizers, the KKT-based allocation, the reactive
   baseline) and the requirements (all optimizers from scratch, SciPy only for cross-checks). Following
   that plan, Claude wrote most of the code and tests, ran the experiments, and drafted the text of this
   notebook, the slides and the speaker script. All results in this notebook come from running the code
   shown here; they were checked against SciPy and finite differences, and with unit tests in the
   project repository.
""")

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print("wrote", OUT, len(C), "cells")
