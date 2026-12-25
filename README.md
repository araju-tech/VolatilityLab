# VolatilityLab

**A calculus-based investigation of option pricing, implied volatility, and numerical approximation.**

VolatilityLab is an interactive Python application exploring how first- and second-order derivatives can approximate changes in the price of an option. It combines market-data processing with numerical methods and a reproducible accuracy experiment.

## Research question

How much does including the second derivative of option price improve the accuracy of a Taylor approximation as the underlying stock price changes?

## Explore the dashboard

- **Market surface:** Retrieve SPY options chains, estimate implied volatility by solving the Black–Scholes equation, and interpolate a three-dimensional surface across strike and time to expiry.
- **Taylor lab:** Adjust option inputs and compare full Black–Scholes repricing with first- and second-order Taylor approximations. Inspect Delta, Gamma, Vega and approximation errors interactively.
- **Accuracy study:** Evaluate the approximations across option contracts with different strikes and expirations, using symmetric simulated stock-price shocks. View error statistics by shock magnitude, expiration and moneyness.

## Mathematical approach

For an option value V as a function of underlying price S, with all other model inputs fixed:

```math
V(S+h) \approx V(S)+\Delta h
```

```math
V(S+h) \approx V(S)+\Delta h+\frac{\Gamma h^2}{2}
```

Here, Delta is the first derivative of option price with respect to S, and Gamma is its second derivative. Vega measures sensitivity to volatility. The implementation compares analytical Greeks with central finite-difference estimates, then uses Delta and Gamma to construct the Taylor polynomials. Near the expansion point, the quadratic polynomial captures curvature that a tangent line cannot.

To obtain model-implied volatility from quotes, the application solves the equation V(sigma) minus the quoted price equals zero, using Brent's root-finding method. An interpolated surface is created from the resulting contract-level volatilities.

## Preliminary experiment

A saved SPY snapshot collected on December 25, 2026 contained 2,368 cleaned contracts, of which 1,436 out-of-the-money contracts had valid modeled implied volatilities. The study evaluated each retained contract at eight symmetric simulated price shocks, giving **11,488 contract/shock scenarios**.

| Absolute stock price shock | First-order MAE ($/share) | Second-order MAE ($/share) | MAE reduction | Quadratic better |
| --- | ---: | ---: | ---: | ---: |
| 1% | 0.1349 | 0.0079 | 94.15% | 100.00% |
| 3% | 1.2037 | 0.2067 | 82.83% | 99.09% |
| 5% | 3.2839 | 0.9046 | 72.45% | 95.51% |
| 10% | 12.1547 | 5.9206 | 51.29% | 79.56% |

**Interpretation:** Adding the curvature term substantially reduced mean absolute pricing error for small moves in this experiment, but its advantage diminished as the perturbations grew. The quadratic approximation did not always outperform the linear approximation.

These are preliminary results from an after-hours holiday snapshot, using quote-derived model inputs and simulated price shocks. They compare approximations with full Black–Scholes repricing, not with future observed market prices. A trading-hours replication is needed before treating the snapshot as representative of normal market conditions.

## Getting started

Install Python 3.12 and clone or download the repository. From the project directory, create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you already have an active PyCharm project virtual environment, skip the first two commands.

### 1. Verify the mathematical implementation offline

```bash
python iv_surface.py --self-test
python greeks.py --self-test
python taylor_pricing.py --self-test
python experiments.py --self-test
```

These checks cover put-call parity, implied-volatility round trips, analytical versus numerical Greeks, Taylor approximation behavior and a synthetic experiment pipeline.

### 2. Collect an option snapshot

During regular U.S. trading hours, excluding holidays:

```bash
python iv_surface.py --save-snapshot
```

The saved CSV and JSON metadata are placed in the local `data/` folder. The interactive implied-volatility surface is written to `output/`. Outside trading hours, `--use-last-price` allows exploratory use of stale last trades when quotes are missing; interpret those results cautiously.

### 3. Run the accuracy experiment

Replace the placeholder with the actual saved CSV filename:

```bash
python experiments.py --snapshot data/SPY_YYYYMMDD_HHMM.csv
```

The `output/experiment/` folder contains scenario-level results, group summaries, and an interactive HTML report.

### 4. Launch the dashboard

```bash
python -m streamlit run app.py
```

Choose your saved market snapshot or the bundled synthetic teaching demo from the sidebar. The demo works immediately after installation, without retrieving or publishing market quotes. It uses fictional Black–Scholes option prices with a deliberately constructed volatility skew and term structure. Its results are separate from the preliminary SPY experiment above. Regenerate it with `python generate_demo.py`.

## Repository structure

| Module | Responsibility |
| --- | --- |
| `data_loader.py` | Fetch and clean option quotes; save and reload snapshots |
| `iv_surface.py` | Black–Scholes pricing, implied volatility, interpolation, 3D visualization |
| `greeks.py` | Analytical and numerical Delta, Gamma and Vega |
| `taylor_pricing.py` | Taylor pricing approximations, error calculation, comparison charts |
| `experiments.py` | Contract-level simulation and aggregation of numerical errors |
| `app.py` | Streamlit dashboard |
| `generate_demo.py` | Reproducible synthetic example generator |
| `demo/` | Fictional option chain and model inputs for the public demo |

Raw market snapshots, private environment files, and generated output are excluded from Git. Data is sourced via Yahoo Finance using yfinance; availability is subject to the provider.

## Scope and limitations

- The reference is Black–Scholes model repricing, not a market-price forecast or a trading strategy.
- The model holds volatility, time, interest rates and dividends fixed during each stock-price shock.
- SPY options allow American-style exercise, whereas Black–Scholes assumes European-style exercise. The application focuses on out-of-the-money options to reduce, not eliminate, this mismatch.
- Interpolation is descriptive and does not enforce all static arbitrage conditions.
- The initial experiment uses one holiday snapshot and unweighted contract/shock pairs; it does not establish performance across different market regimes.
- Quotes may be stale, delayed, or unavailable. No real trades are executed.

## Development

VolatilityLab was produced as an AI-assisted learning project using Python. AI tools assisted with implementation and debugging; the application and self-tests were run on a local Mac. The project emphasizes understanding the calculus, checking numerical results, and clearly documenting assumptions.
