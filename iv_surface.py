"""
iv_surface.py
=============
Black-Scholes-Merton pricing, implied-volatility root-finding, and an
interactive 3-D implied-volatility surface.

The big idea
------------
Black-Scholes-Merton (BSM) turns five observable inputs (S, K, T, r, q) plus
one unobservable input, volatility sigma, into an option price:

        price = BSM(sigma)

The market tells us the price. *Implied volatility* runs the formula
backwards: find the sigma that makes BSM(sigma) equal the market price.
That is a root-finding problem:

        f(sigma) = BSM(sigma) - market_price = 0

If BSM were the whole truth, every strike and expiry would give the same
sigma and the surface would be flat. It isn't: real surfaces have a "skew"
(downside puts are expensive because investors pay for crash protection) and
a term structure. That shape is what this module measures and draws.

Run it:
    python iv_surface.py                        # live data -> output/SPY_iv_surface.html
    python iv_surface.py --snapshot data/SPY_20261204_1130.csv   # offline re-run
    python iv_surface.py --self-test            # check the math, no internet needed
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, griddata
from scipy.optimize import brentq
from scipy.spatial import Delaunay
from scipy.stats import norm

# Search interval for sigma: 0.01% to 500% annualised volatility.
SIGMA_LO, SIGMA_HI = 1e-4, 5.0


# ===========================================================================
# 1. Black-Scholes-Merton closed form
# ===========================================================================
def _d1_d2(S, K, T, r, q, sigma):
    """The two standardised distances that appear in the BSM formula.

        d1 = [ ln(S/K) + (r - q + sigma^2 / 2) T ] / (sigma sqrt(T))
        d2 = d1 - sigma sqrt(T)

    Intuition: d2 measures how many standard deviations the (log) stock must
    move for the option to finish in the money, so N(d2) is the risk-neutral
    probability that a call is exercised.
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    return d1, d1 - sigma * sqrt_T


def bsm_price(S, K, T, r, q, sigma, option_type: str = "call"):
    """European option price under Black-Scholes-Merton with dividend yield q.

        Call = S e^(-qT) N(d1) - K e^(-rT) N(d2)
        Put  = K e^(-rT) N(-d2) - S e^(-qT) N(-d1)

    Calculus connection: N(d) is the standard normal CDF,

        N(d) = integral from -inf to d of  (1/sqrt(2 pi)) e^(-x^2/2) dx,

    the area under the bell curve to the left of d. That integral has no
    elementary antiderivative, so scipy evaluates it numerically. The whole
    formula is itself the closed-form answer to an integral: the discounted
    expected payoff, integral of max(S_T - K, 0) times the lognormal density.

    Works on scalars or NumPy arrays (vectorised).
    """
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    disc_S = S * np.exp(-q * T)      # stock price minus the PV of dividends
    disc_K = K * np.exp(-r * T)      # strike discounted back to today
    if option_type == "call":
        return disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2)
    if option_type == "put":
        return disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1)
    raise ValueError("option_type must be 'call' or 'put'")


def bsm_vega(S, K, T, r, q, sigma):
    """Vega = dPrice/dsigma (identical for calls and puts).

        Vega = S e^(-qT) phi(d1) sqrt(T),   phi = standard normal density

    Vega is always > 0, so price is *strictly increasing* in sigma. That is
    exactly what makes implied volatility well defined: a strictly increasing
    continuous function crosses any level at most once, so the root is unique.
    """
    d1, _ = _d1_d2(S, K, T, r, q, sigma)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def no_arbitrage_bounds(S, K, T, r, q, option_type: str = "call") -> tuple[float, float]:
    """Range of prices any sigma in (0, inf) can produce.

    As sigma -> 0 the BSM price falls to the discounted intrinsic value;
    as sigma -> inf it rises to S e^(-qT) (call) or K e^(-rT) (put).
    A market price outside this interval has no implied volatility.
    """
    disc_S, disc_K = S * np.exp(-q * T), K * np.exp(-r * T)
    if option_type == "call":
        return max(disc_S - disc_K, 0.0), disc_S
    return max(disc_K - disc_S, 0.0), disc_K


# ===========================================================================
# 2. Implied volatility: root-finding
# ===========================================================================
def implied_volatility(price: float, S: float, K: float, T: float, r: float, q: float,
                       option_type: str = "call", lo: float = SIGMA_LO,
                       hi: float = SIGMA_HI, tol: float = 1e-8) -> float:
    """Solve BSM(sigma) = price for sigma using Brent's method.

    Why a root is guaranteed (Intermediate Value Theorem):
        f(sigma) = BSM(sigma) - price is continuous. If f(lo) < 0 < f(hi),
        the IVT guarantees some sigma* in (lo, hi) with f(sigma*) = 0, and
        positive vega (see ``bsm_vega``) makes it the only one.

    How ``brentq`` finds it:
        * Bisection is the IVT turned into an algorithm: halve the bracket,
          keep the half where f changes sign. It can't fail, but it is slow
          (one binary digit of accuracy per step).
        * The secant method and inverse quadratic interpolation approximate f
          by a line or parabola through recent points and jump to where that
          approximation hits zero. Fast, but they can overshoot.
        * Brent's method takes the fast step when it is safe and falls back to
          bisection when it isn't, so it is both guaranteed and fast.

    Returns NaN when no valid sigma exists (price outside no-arbitrage bounds).
    """
    if not (T > 0 and price > 0):
        return np.nan
    lower, upper = no_arbitrage_bounds(S, K, T, r, q, option_type)
    if not lower < price < upper:
        return np.nan

    def f(sigma):
        return bsm_price(S, K, T, r, q, sigma, option_type) - price

    if f(lo) * f(hi) > 0:          # no sign change -> no bracketed root
        return np.nan
    return brentq(f, lo, hi, xtol=tol, maxiter=200)


def implied_volatility_newton(price: float, S: float, K: float, T: float, r: float,
                              q: float, option_type: str = "call", sigma0: float = 0.2,
                              tol: float = 1e-8, max_iter: int = 50) -> tuple[float, int]:
    """Newton-Raphson alternative, for learning and comparison.

    Replace f by its tangent line at sigma_n (a linear approximation) and
    jump to where the tangent hits zero:

        sigma_{n+1} = sigma_n - f(sigma_n) / f'(sigma_n),   f' = vega

    Newton converges quadratically near the root (the number of correct
    digits roughly doubles each step). But for deep out-of-the-money options
    vega is close to 0, the tangent is almost flat, and the step explodes.
    That is why the production solver above uses bracketed Brent.

    Returns (sigma, iterations_used); sigma is NaN if it failed.
    """
    sigma = sigma0
    for i in range(1, max_iter + 1):
        diff = bsm_price(S, K, T, r, q, sigma, option_type) - price
        vega = bsm_vega(S, K, T, r, q, sigma)
        if vega < 1e-10:
            return np.nan, i
        sigma -= diff / vega
        if sigma <= 0:
            return np.nan, i
        if abs(diff) < tol:
            return sigma, i
    return np.nan, max_iter


# ===========================================================================
# 3. From option chain to implied volatilities
# ===========================================================================
def compute_implied_vols(snapshot, otm_only: bool = True) -> pd.DataFrame:
    """Back out an implied volatility for every contract in a MarketSnapshot.

    Out-of-the-money (OTM) selection, on by default:
        For each strike we keep the OTM option, meaning puts with K < F and
        calls with K >= F, where F = S e^((r-q)T) is the forward price. Two
        reasons:
          1. OTM options are the liquid ones; deep ITM quotes are wide and stale.
          2. SPY options are *American* (exercisable early), but BSM prices
             *European* options. The early-exercise premium is tiny for OTM
             options and can be large for deep ITM ones, so using OTM options
             keeps the BSM model error small.

    Adds columns: forward, log_moneyness = ln(K/F), iv.
    """
    df = snapshot.options.copy()
    S, r, q = snapshot.spot, snapshot.rate, snapshot.div_yield

    df["forward"] = S * np.exp((r - q) * df["T"])
    df["log_moneyness"] = np.log(df["strike"] / df["forward"])

    if otm_only:
        is_otm = (((df["option_type"] == "call") & (df["strike"] >= df["forward"]))
                  | ((df["option_type"] == "put") & (df["strike"] < df["forward"])))
        df = df[is_otm].copy()

    df["iv"] = [
        implied_volatility(p, S, K, T, r, q, kind)
        for p, K, T, kind in zip(df["mid"], df["strike"], df["T"], df["option_type"])
    ]

    n_total = len(df)
    df = df.dropna(subset=["iv"])
    df = df[df["iv"].between(0.01, 3.0)]     # discard numerically silly results
    print(f"Implied vols solved for {len(df)} of {n_total} contracts "
          f"({n_total - len(df)} had no valid root)")

    # Sanity check against Yahoo's own IV column. Yahoo uses its own rate and
    # dividend conventions, so expect a small gap, not an exact match.
    if "yf_iv" in df.columns:
        gap = (df["iv"] - pd.to_numeric(df["yf_iv"], errors="coerce")).abs().median()
        if np.isfinite(gap):
            print(f"  median |our IV - Yahoo IV| = {gap * 100:.2f} vol points")

    return df.reset_index(drop=True)


def atm_term_structure(iv_df: pd.DataFrame) -> pd.DataFrame:
    """At-the-money IV for each expiration (the surface's "spine").

    Linearly interpolates each expiry's smile at log-moneyness 0 (K = F).
    """
    rows = []
    for exp, grp in iv_df.groupby("expiration"):
        grp = grp.sort_values("log_moneyness")
        x, y = grp["log_moneyness"].to_numpy(), grp["iv"].to_numpy()
        if len(grp) < 2 or not x.min() <= 0 <= x.max():
            continue
        rows.append({"expiration": exp, "days": round(grp["T"].iloc[0] * 365, 1),
                     "atm_iv_%": round(float(np.interp(0.0, x, y)) * 100, 2)})
    return pd.DataFrame(rows)


# ===========================================================================
# 4. Interpolating a smooth surface
# ===========================================================================
def build_surface(iv_df: pd.DataFrame, spot: float, n_strikes: int = 60,
                  n_maturities: int = 40, method: str = "rbf",
                  smoothing: float = 1e-3):
    """Interpolate scattered (moneyness, T, IV) points onto a regular grid.

    The market gives IVs only at listed strikes and expiries: scattered
    points. To draw a surface we need z = IV(m, T) on a grid.

    ``method="rbf"`` (default): a *thin-plate spline*. Among all smooth
    surfaces that (nearly) pass through the data, it is the one with the
    least "bending energy"

        E = double integral of ( f_mm^2 + 2 f_mT^2 + f_TT^2 ) dm dT,

    built from the second partial derivatives, i.e. the curvature you met
    with f''(x) in single-variable calculus. ``smoothing > 0`` lets the
    surface miss each point slightly instead of chasing quote noise.

    ``method="linear"``: piecewise-linear over triangles between data points.
    No overshoot, but the surface looks faceted.

    Both axes are rescaled to [0, 1] first so neither dominates the distance
    calculations. Grid points outside the region the data covers (its convex
    hull) are set to NaN: we only interpolate, never extrapolate.

    Returns (M, T, IV), three 2-D arrays of shape (n_maturities, n_strikes).
    """
    # Average duplicates (same strike & expiry), which would break the spline.
    pts_df = (iv_df.groupby(["T", "strike"], as_index=False)["iv"].mean())
    if pts_df["T"].nunique() < 3:
        raise ValueError("Need at least 3 expirations to build a surface.")

    m = (pts_df["strike"] / spot).to_numpy()
    T = pts_df["T"].to_numpy()
    iv = pts_df["iv"].to_numpy()

    # Grid limits: clip extreme strikes (1st/99th percentile) to avoid sparse edges.
    m_lo, m_hi = np.percentile(m, [1, 99])
    T_lo, T_hi = T.min(), T.max()
    M_grid, T_grid = np.meshgrid(np.linspace(m_lo, m_hi, n_strikes),
                                 np.linspace(T_lo, T_hi, n_maturities))

    def scale(x_m, x_T):
        return np.column_stack([(x_m - m_lo) / (m_hi - m_lo), (x_T - T_lo) / (T_hi - T_lo)])

    data_pts = scale(m, T)
    grid_pts = scale(M_grid.ravel(), T_grid.ravel())

    if method == "rbf":
        # For very large inputs, use only nearby points for speed.
        neighbors = None if len(iv) <= 3000 else 200
        spline = RBFInterpolator(data_pts, iv, kernel="thin_plate_spline",
                                 smoothing=smoothing, neighbors=neighbors)
        Z = spline(grid_pts)
    elif method == "linear":
        Z = griddata(data_pts, iv, grid_pts, method="linear")
    else:
        raise ValueError("method must be 'rbf' or 'linear'")

    outside = Delaunay(data_pts).find_simplex(grid_pts) < 0
    Z[outside] = np.nan
    Z = np.clip(Z, 0.5 * iv.min(), 1.5 * iv.max())   # guard against spline overshoot
    return M_grid, T_grid, Z.reshape(M_grid.shape)


# ===========================================================================
# 5. Interactive 3-D plot
# ===========================================================================
# Sequential single-hue ramp (light -> dark blue): higher IV reads as darker.
IV_COLORSCALE = [[0.0, "#d6e6f5"], [0.5, "#4a8cc7"], [1.0, "#0b2f5b"]]


def plot_surface(M, T_grid, Z, iv_df: pd.DataFrame, snapshot, show_points: bool = True):
    """Plotly figure: interpolated surface plus the raw market IVs as dots.

    Drag to rotate, scroll to zoom, hover for values. Click "Market IVs" in
    the legend to hide the dots and see the bare surface.
    """
    import plotly.graph_objects as go   # imported here so the self-test runs without plotly

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=M, y=T_grid * 365, z=Z * 100,
        colorscale=IV_COLORSCALE,
        colorbar=dict(title="IV (%)", thickness=14),
        name="Interpolated surface", showlegend=True,
        hovertemplate="K/S %{x:.3f}<br>%{y:.0f} days<br>IV %{z:.1f}%<extra></extra>",
    ))
    if show_points:
        fig.add_trace(go.Scatter3d(
            x=iv_df["strike"] / snapshot.spot, y=iv_df["T"] * 365, z=iv_df["iv"] * 100,
            mode="markers", name="Market IVs",
            marker=dict(size=2.5, color="#3d3d3d"),
            customdata=np.stack([iv_df["strike"], iv_df["option_type"]], axis=-1),
            hovertemplate=("%{customdata[1]} K=%{customdata[0]}<br>"
                           "%{y:.0f} days<br>IV %{z:.1f}%<extra></extra>"),
        ))
    fig.update_layout(
        title=(f"{snapshot.ticker} implied volatility surface | S = {snapshot.spot:.2f}, "
               f"r = {snapshot.rate:.2%}, q = {snapshot.div_yield:.2%} | "
               f"{pd.Timestamp(snapshot.timestamp):%Y-%m-%d %H:%M}"),
        template="plotly_white",
        width=1050, height=760,
        legend=dict(x=0.02, y=0.98),
        scene=dict(
            xaxis_title="Moneyness K/S",
            yaxis_title="Days to expiry",
            zaxis_title="Implied volatility (%)",
            camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.9)),
        ),
    )
    return fig


# ===========================================================================
# 6. Self-test: verify the math without any market data
# ===========================================================================
def self_test() -> None:
    """Round-trip and parity checks you can run offline."""
    S, K, T, r, q, sigma = 600.0, 620.0, 0.5, 0.04, 0.012, 0.22

    call = bsm_price(S, K, T, r, q, sigma, "call")
    put = bsm_price(S, K, T, r, q, sigma, "put")

    # Put-call parity: C - P = S e^(-qT) - K e^(-rT), a model-free identity.
    parity_gap = (call - put) - (S * np.exp(-q * T) - K * np.exp(-r * T))
    print(f"call = {call:.4f}, put = {put:.4f}, put-call parity error = {parity_gap:.2e}")

    # Round trip: price at a known sigma, then recover sigma from that price.
    iv_call = implied_volatility(call, S, K, T, r, q, "call")
    iv_put = implied_volatility(put, S, K, T, r, q, "put")
    print(f"Brent recovered sigma: call {iv_call:.10f}, put {iv_put:.10f} (true {sigma})")

    # Vega check: analytic derivative vs a central finite difference
    # (a preview of greeks.py): f'(x) ~ [f(x+h) - f(x-h)] / (2h), error O(h^2).
    h = 1e-4
    fd_vega = (bsm_price(S, K, T, r, q, sigma + h) - bsm_price(S, K, T, r, q, sigma - h)) / (2 * h)
    print(f"vega analytic = {bsm_vega(S, K, T, r, q, sigma):.6f}, "
          f"central difference = {fd_vega:.6f}")

    # Newton vs Brent with a poor starting guess (sigma0 = 5%). Near the money
    # Newton still converges in a few steps; for the deep OTM strike K=800,
    # vega at sigma0 is almost 0, so the tangent-line step is useless (NaN),
    # while bracketed Brent still succeeds.
    for strike in (600.0, 800.0):
        price = bsm_price(S, strike, T, r, q, sigma, "call")
        nt_sigma, iters = implied_volatility_newton(price, S, strike, T, r, q, "call", sigma0=0.05)
        print(f"K={strike:.0f}: Newton from sigma0=0.05 -> {nt_sigma:.6f} after {iters} step(s); "
              f"Brent -> {implied_volatility(price, S, strike, T, r, q, 'call'):.6f}")

    assert abs(parity_gap) < 1e-10
    assert abs(iv_call - sigma) < 1e-7 and abs(iv_put - sigma) < 1e-7
    print("All checks passed.")


# ===========================================================================
# Command line
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Build an implied-volatility surface.")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--snapshot", help="CSV saved by data_loader (offline mode)")
    parser.add_argument("--save-snapshot", action="store_true",
                        help="save the live data to data/ for later offline runs")
    parser.add_argument("--use-last-price", action="store_true",
                        help="after hours: use last trade price when no live quote")
    parser.add_argument("--method", choices=["rbf", "linear"], default="rbf")
    parser.add_argument("--smoothing", type=float, default=1e-3)
    parser.add_argument("--out", default=None, help="output HTML path")
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    parser.add_argument("--self-test", action="store_true", help="run math checks and exit")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if args.snapshot:
        from data_loader import MarketSnapshot
        snapshot = MarketSnapshot.load(args.snapshot)
        print(f"Loaded snapshot {args.snapshot} ({len(snapshot.options)} contracts)")
    else:
        from data_loader import load_market_snapshot
        snapshot = load_market_snapshot(args.ticker,
                                        use_last_price_if_no_quote=args.use_last_price)
        if args.save_snapshot:
            print(f"Snapshot saved to {snapshot.save()}")

    iv_df = compute_implied_vols(snapshot)
    print("\nATM term structure:")
    print(atm_term_structure(iv_df).to_string(index=False))

    M, T_grid, Z = build_surface(iv_df, snapshot.spot, method=args.method,
                                 smoothing=args.smoothing)
    fig = plot_surface(M, T_grid, Z, iv_df, snapshot)

    out = Path(args.out or f"output/{snapshot.ticker}_iv_surface.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out)   # self-contained HTML: opens offline in any browser
    print(f"\nSurface written to {out.resolve()}")
    if not args.no_show:
        fig.show()


if __name__ == "__main__":
    main()
