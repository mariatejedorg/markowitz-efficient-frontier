# 📊 Markowitz Portfolio Optimization

> From measuring risk to deciding what to hold: the efficient frontier, the minimum-variance portfolio, and the maximum-Sharpe (tangency) portfolio, computed on 8 real European stocks.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-constrained%20optimization-8CAAE6?logo=scipy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-market%20data-blueviolet)
![tests](https://github.com/mariatejedorg/markowitz-efficient-frontier/actions/workflows/tests.yml/badge.svg)

---

## What it does

Implements **Markowitz (1952) mean-variance portfolio optimization**: given the expected return and covariance matrix of a set of assets, it computes the **efficient frontier** (the set of portfolios offering the lowest risk for each level of return), the **minimum-variance portfolio**, and the **maximum-Sharpe portfolio** (the tangency portfolio with the risk-free asset — where the Capital Market Line touches the frontier). All three are solved as constrained optimization problems (`scipy.optimize.minimize`, SLSQP) over portfolio return/risk formulas that are written out explicitly.

The investable universe is the same 8 liquid European/Spanish stocks used in Project 1; the IBEX 35 and S&P 500 indices are plotted as reference points (you can't literally invest in an index directly, so they don't enter the optimization) to see how the optimized portfolios compare against them.

## Why this project is different from the rest of the portfolio

Every prior project **measures** risk (historical volatility, VaR, GARCH) or **prices** something (options, credit risk) — this is the first **prescriptive** project: given the risk already measured, it decides what to actually hold. It's the natural next step after Projects 1, 5 and 8.

## Dashboard preview

| Efficient frontier | Portfolio composition |
|---|---|
| ![Efficient frontier](outputs/efficient_frontier.png) | ![Portfolio weights](outputs/portfolio_weights.png) |

The full interactive version is in [`outputs/dashboard.html`](outputs/dashboard.html): just double-click to open it, no server required.

## Project structure

```
markowitz-efficient-frontier/
├── README.md
├── requirements.txt
├── config/
│   └── portfolio.py         <- investable universe, benchmarks, risk-free rate, frontier resolution
├── data/                    <- cached price snapshots (record, not a read cache)
├── notebooks/               <- Jupyter exploration
├── src/
│   ├── data.py                  <- historical prices -> daily log returns, multi-ticker (yfinance)
│   ├── markowitz.py               <- the model: mean/cov, min-variance, efficient frontier, max-Sharpe
│   ├── visualize.py                 <- static charts (matplotlib): frontier + portfolio composition
│   ├── dashboard.py                   <- interactive dashboard (Plotly) -> outputs/dashboard.html
│   └── main.py                          <- orchestrates the pipeline
└── outputs/                 <- generated charts and dashboard
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

On completion, the console prints the return/risk/Sharpe of each reference portfolio and the composition of the maximum-Sharpe portfolio, and the following are generated in `outputs/`: `efficient_frontier.png`, `portfolio_weights.png` and `dashboard.html`.

### A note on SSL certificates
Same mechanism as in the earlier projects: if `yfinance` fails with `CERTIFICATE_VERIFY_FAILED` (typical with antivirus software that inspects HTTPS traffic, e.g. Norton), `src/data.py` automatically uses a local certificate bundle at `.certs/cacert.pem` if present.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check each optimal portfolio against its closed form when one exists (two-asset minimum variance, the matrix formulas for minimum variance and for the tangency portfolio) and against thousands of random long-only portfolios that must never beat it, and that the frontier is valid, increasing in risk and never dominated. The tests run offline on synthetic data: they never download anything and never write into `outputs/` or `data/`.

## The model

For a weight vector `w` (one per asset, `sum(w)=1`), with annualized expected return vector `mu` and annualized covariance matrix `Sigma`, both estimated from daily **simple** returns (`exp(r) − 1` of the log returns), because `w' * mu` is the portfolio's return only for simple returns:

```
portfolio return:      R(w) = w' * mu
portfolio risk:        sigma(w) = sqrt(w' * Sigma * w)
```

Three reference portfolios, all solved with `scipy.optimize.minimize` (SLSQP) over the formulas above, long-only (`0 <= w <= 1`, no short-selling — the standard first-pass constraint):

1. **Minimum variance**: minimize `sigma(w)^2` subject to `sum(w)=1`.
2. **Efficient frontier**: repeat the minimization above adding the constraint `w'*mu = target`, for a grid of targets between the minimum-variance return and the highest-`mu` asset's return — each point on the grid is a distinct optimal portfolio; the curve they trace is the efficient frontier.
3. **Maximum Sharpe (tangency portfolio)**: maximize `(R(w) - r_f) / sigma(w)`. Geometrically, it's the point on the frontier where the line from `(0, r_f)` is tangent — the **Capital Market Line**.

An **equal-weighted** portfolio (`w_i = 1/N`) is added as a naive benchmark that uses no information from `mu` or `Sigma` at all.

## Correction (December 2026)

Three corrections, all on the same data:

- **The asset names were attached to the wrong assets.** yfinance returns the price columns in alphabetical order, not in the order requested, and the project labels each asset by its position in `TICKERS`. The weights were right but the names were crossed: the previously published maximum-Sharpe composition "Iberdrola 43.5%, LVMH 28.4%, SAP 23.2%, Inditex 4.9%" was in fact Iberdrola, Banco Santander, Repsol and ASML (Iberdrola was right by coincidence), and the two benchmarks had swapped names. `download_prices` now returns the columns in the requested order, and a test checks it.
- **μ and Σ came from log returns.** A portfolio's return is the weighted average of its assets' *simple* returns; with log returns `w' * mu` is not the portfolio's return, and each asset's μ is understated by about σ²/2, more for the volatile ones. μ and Σ are now estimated on simple returns. On the same returns (8 stocks, 12 December 2023 to 9 December 2026), the minimum-variance return goes from +20.46% to +23.23%, maximum Sharpe from +28.67% (Sharpe 1.82) to +31.08% (2.03) and equal-weighted from +17.08% to +21.36%. These are arithmetic expected returns (mean daily return × 252), the quantity Markowitz works with, so they are above each portfolio's compound annual growth.
- **The optimizer stopped early.** SLSQP stops by default when the variance improves by less than 1e-6, which near the optimum left the weights about one percentage point from the true minimum. With `ftol = 1e-12` the minimum-variance and tangency portfolios match their closed forms to 1e-6, and the tests now check that.

## Results

_(live data on 9 December 2026: the same 8-stock universe as Project 1, 764 daily returns from 12 December 2023)_

| Portfolio | Return | Volatility | Sharpe |
|---|---|---|---|
| Minimum variance | +23.23% | 11.63% | 1.61 |
| Maximum Sharpe | +31.07% | 13.07% | 2.03 |
| Equal-weighted | +21.38% | 15.73% | 1.07 |
| IBEX 35 (benchmark, not investable) | +22.38% | 15.54% | — |
| S&P 500 (benchmark, not investable) | +15.94% | 15.48% | — |

**Maximum-Sharpe portfolio composition**: Iberdrola 50.3%, Repsol 24.1%, Banco Santander 17.8%, ASML 4.0%, Inditex 3.1% — the other 3 of 8 assets (Airbus, LVMH, SAP) get essentially zero weight.

## Key findings

- **Diversification is directly measurable, not just a slogan**: the minimum-variance portfolio's volatility (11.63%) is *lower than the least volatile individual stock* (Iberdrola, 15.61%) — combining imperfectly-correlated assets produces a portfolio safer than its single safest ingredient, the concrete payoff of `Sigma` having off-diagonal terms less than 1.
- **The maximum-Sharpe portfolio beats every individual asset and the equal-weighted portfolio on Sharpe by construction** (2.03 vs. the best individual stock at 1.48, vs. 1.07 equal-weighted) — that's not a coincidence, it's exactly what the optimizer is asked to do. The real question is whether it's *trustworthy going forward*, and the next finding is why the honest answer is "not entirely."
- **The optimizer's textbook flaw shows up immediately: it's dangerously concentrated.** Three of the 8 stocks get essentially zero weight, and 50.3% sits in a single name (Iberdrola). This is the classic Michaud critique of Markowitz optimization: because `mu` and `Sigma` are *estimates*, not known constants, the optimizer routes weight aggressively toward whichever assets *happened* to look best in the specific historical window used — it "maximizes estimation error" as much as it maximizes genuine risk-adjusted return. A production version would need shrinkage estimators for `Sigma`, resampling, or explicit position caps to control this.

## Concepts to be able to explain in an interview

- **The efficient frontier and the Capital Market Line**: why the tangency portfolio is the *only* risky portfolio a rational investor combines with the risk-free asset (the Separation Theorem), and why every point on the CML dominates every point on the frontier except the tangency portfolio itself.
- **Why long-only changes the problem**: without the `0<=w<=1` bounds, Markowitz optimization is a linear-algebra problem with a closed-form solution; the bounds turn it into a genuine constrained numerical optimization (which is why `scipy.optimize` is needed here at all, unlike a plain closed-form matrix computation).
- **Estimation error and the Michaud critique**: why an optimizer that looks mathematically optimal on historical `mu`/`Sigma` can perform poorly out-of-sample, and why practitioners rarely use raw Markowitz output unmodified.
- **Sharpe ratio as the object actually being optimized**: why maximizing Sharpe, not return alone, is what "efficient" means in this context — and why a very low-volatility, very low-return asset can still have a mediocre Sharpe despite "looking safe."
