"""Compare first- and second-order Taylor approximations of option prices.

Research question: How much does including the second derivative improve
local price estimates when the underlying stock price changes?

All quantities except the stock price are held constant. The reference
is Black-Scholes model repricing, not a forecast of observed market prices.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from greeks import analytical_greeks
from iv_surface import bsm_price


def price_approximations(spot, strike, time, rate, dividend_yield, volatility,
                         option_type, new_spots):
    """Calculate full model prices and Taylor approximations.

    Let V(S) denote option price:

        Linear:     V(S + h) ~= V(S) + Delta * h
        Quadratic:  V(S + h) ~= V(S) + Delta * h + Gamma * h^2 / 2

    Delta is dV/dS and Gamma is d²V/dS², evaluated at the original spot.
    The error is always measured against exact Black-Scholes repricing,
    holding time, interest rates, dividends and volatility fixed.
    """
    # analytical_greeks validates the original model inputs.
    greeks = analytical_greeks(spot, strike, time, rate, dividend_yield,
                               volatility, option_type)
    new_spots = np.asarray(new_spots, dtype=float)
    if new_spots.ndim != 1 or new_spots.size == 0:
        raise ValueError("new_spots must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(new_spots)) or np.any(new_spots <= 0):
        raise ValueError("Every new stock price must be positive and finite.")

    base_price = float(bsm_price(spot, strike, time, rate, dividend_yield,
                                 volatility, option_type))
    change = new_spots - spot

    # First-order Taylor polynomial: the tangent line at the base price.
    linear = base_price + greeks.delta * change

    # Second-order polynomial: tangent plus the local curvature correction.
    quadratic = linear + 0.5 * greeks.gamma * change ** 2

    reference = np.asarray(
        bsm_price(new_spots, strike, time, rate, dividend_yield,
                  volatility, option_type)
    )

    # Do not clamp negative Taylor estimates. They reveal where an
    # approximation breaks down, even though the model price is nonnegative.
    return pd.DataFrame({
        "spot": new_spots,
        "shock_pct": change / spot * 100,
        "reference_price": reference,
        "linear_price": linear,
        "quadratic_price": quadratic,
        "linear_abs_error": np.abs(linear - reference),
        "quadratic_abs_error": np.abs(quadratic - reference),
    })


def make_plot(results, spot, strike, days, volatility, option_type):
    """Create an interactive two-panel chart with consistent price units."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Option price comparison", "Absolute approximation error"),
        row_heights=[0.60, 0.40], vertical_spacing=0.11,
    )

    colors = {"exact": "#17365d", "linear": "#e69f00", "quadratic": "#009e73"}
    for column, label, color, dash in (
        ("reference_price", "Black–Scholes reference", colors["exact"], "solid"),
        ("linear_price", "First-order (Delta)", colors["linear"], "dash"),
        ("quadratic_price", "Second-order (Delta + Gamma)", colors["quadratic"], "dot"),
    ):
        fig.add_trace(go.Scatter(
            x=results["shock_pct"], y=results[column],
            name=label, mode="lines", line={"color": color, "width": 3, "dash": dash},
        ), row=1, col=1)

    for column, label, color in (
        ("linear_abs_error", "First-order absolute error", colors["linear"]),
        ("quadratic_abs_error", "Second-order absolute error", colors["quadratic"]),
    ):
        fig.add_trace(go.Scatter(
            x=results["shock_pct"], y=results[column], name=label,
            mode="lines", line={"color": color, "width": 3},
        ), row=2, col=1)

    fig.add_vline(x=0, line_dash="dash", line_color="#a0a0a0")
    fig.update_xaxes(title_text="Stock price change (%)", row=2, col=1)
    fig.update_yaxes(title_text="Option price ($/share)", row=1, col=1)
    fig.update_yaxes(title_text="Absolute error ($/share)", row=2, col=1)
    fig.update_layout(
        title=f"VolatilityLab | {option_type.title()} option, S={spot:.2f}, "
              f"K={strike:.2f}, {days:g} days, IV={volatility:.2%}",
        template="plotly_white", height=820, hovermode="x unified",
        legend={"orientation": "h", "y": -0.14},
        margin={"l": 65, "r": 35, "t": 105, "b": 125},
    )
    return fig


def self_test():
    """Verify exactness at the expansion point and local error behavior."""
    inputs = (100.0, 100.0, 30 / 365, 0.04, 0.01, 0.20)
    count = 0
    for option_type in ("call", "put"):
        result = price_approximations(
            *inputs, option_type, [99.5, 99.75, 100, 100.25, 100.5]
        )
        center = result.iloc[2]
        assert center["linear_abs_error"] < 1e-12
        assert center["quadratic_abs_error"] < 1e-12
        nonzero = result[result["shock_pct"] != 0]
        assert (nonzero["quadratic_abs_error"] < nonzero["linear_abs_error"]).all()
        # On halving a positive shock, first-order error should shrink
        # approximately by 4 (since its leading omitted term is quadratic).
        ratio = result.iloc[4]["linear_abs_error"] / result.iloc[3]["linear_abs_error"]
        assert 3.5 < ratio < 4.5
        count += 1

    # Check validation and array length.
    try:
        price_approximations(*inputs, "call", [0])
        raise AssertionError("Nonpositive stock prices should be rejected.")
    except ValueError:
        pass

    print(f"Local Taylor error tests passed for {count} option types.")
    print("First-order error decreases approximately fourfold when the shock is halved.")
    print("All Taylor checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--days", type=float, default=30)
    parser.add_argument("--rate", type=float, default=0.04)
    parser.add_argument("--div-yield", type=float, default=0.01)
    parser.add_argument("--vol", type=float, default=0.20,
                        help="Annualized volatility as a decimal")
    parser.add_argument("--option-type", choices=("call", "put"), default="call")
    parser.add_argument("--shock-pct", type=float, default=10.0,
                        help="Maximum absolute percentage stock price change")
    parser.add_argument("--points", type=int, default=81,
                        help="Odd number of sample points, including zero shock")
    parser.add_argument("--output", default="output/taylor_comparison.html")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not 0 < args.shock_pct < 100:
        parser.error("shock-pct must be between 0 and 100.")
    if args.points < 3 or args.points % 2 == 0:
        parser.error("points must be an odd integer of at least 3.")

    shock = args.shock_pct / 100
    spots = args.spot * (1 + np.linspace(-shock, shock, args.points))

    try:
        result = price_approximations(
            args.spot, args.strike, args.days / 365, args.rate, args.div_yield,
            args.vol, args.option_type, spots,
        )
    except ValueError as error:
        parser.error(str(error))

    # Show five equally spaced sample shocks, not trading recommendations.
    row_indices = np.linspace(0, len(result) - 1, 5, dtype=int)
    print("Black–Scholes-based scenarios; time, volatility and rates held constant.")
    print(result.iloc[row_indices].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_suffix(".csv")
    result.to_csv(csv_path, index=False)
    print(f"Scenario data saved to {csv_path.resolve()}")

    if not args.no_plot:
        fig = make_plot(result, args.spot, args.strike, args.days, args.vol,
                        args.option_type)
        fig.write_html(output)
        print(f"Interactive comparison saved to {output.resolve()}")


if __name__ == "__main__":
    main()
