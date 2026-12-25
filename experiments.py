"""VolatilityLab: evaluate Taylor approximations across an options snapshot.

The input consists of quoted option contracts with individually estimated IVs.
For each contract, we simulate symmetric stock-price shocks while holding
the other inputs constant. The reference after each shock is full Black–Scholes
repricing, not a subsequently observed market quote.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iv_surface import bsm_price, compute_implied_vols
from taylor_pricing import price_approximations


DEFAULT_SHOCKS = (1.0, 3.0, 5.0, 10.0)


def run_experiments(snapshot, shock_magnitudes=DEFAULT_SHOCKS):
    """Evaluate both Taylor approximations for each filtered OTM contract."""
    magnitudes = sorted({float(value) for value in shock_magnitudes})
    if not magnitudes or not all(np.isfinite(s) and 0 < s < 100 for s in magnitudes):
        raise ValueError("Shock magnitudes must be finite and between 0 and 100.")

    shocks = np.array([-s for s in reversed(magnitudes)] + magnitudes)
    new_spots = snapshot.spot * (1 + shocks / 100)
    iv_df = compute_implied_vols(snapshot)
    if iv_df.empty:
        raise ValueError("No valid implied volatilities in the snapshot.")

    print(f"Testing {len(iv_df):,} contracts at {len(shocks)} simulated price shocks.")
    frames = []
    for row in iv_df.itertuples(index=False):
        result = price_approximations(
            snapshot.spot, row.strike, row.T, snapshot.rate, snapshot.div_yield,
            row.iv, row.option_type, new_spots,
        )
        # Preserve the original contract inputs for reproducibility.
        result["strike"] = row.strike
        result["expiration"] = row.expiration
        result["days"] = row.T * 365
        result["option_type"] = row.option_type
        result["iv"] = row.iv
        result["base_quote"] = row.mid
        result["log_moneyness"] = row.log_moneyness
        result["price_source"] = getattr(row, "price_source", "unspecified")
        frames.append(result)

    scenarios = pd.concat(frames, ignore_index=True)
    scenarios["shock_size_pct"] = scenarios["shock_pct"].abs().round(8)
    scenarios["quadratic_improved"] = (
        scenarios["quadratic_abs_error"] + 1e-10 < scenarios["linear_abs_error"]
    )
    scenarios["expiry_bucket"] = pd.cut(
        scenarios["days"], bins=[0, 30, 90, 180, np.inf],
        labels=["≤30 days", "31–90 days", "91–180 days", ">180 days"],
        include_lowest=True,
    )
    scenarios["moneyness_bucket"] = pd.cut(
        scenarios["log_moneyness"].abs(), bins=[0, .05, .10, .20, np.inf],
        labels=["≤0.05", "0.05–0.10", "0.10–0.20", ">0.20"], include_lowest=True,
    )
    return scenarios


def summarize(scenarios, group_columns):
    """Unweighted statistics across contract/shock pairs.

    MAE reduction compares aggregate mean absolute errors:
    100 * (1 - second-order MAE / first-order MAE).
    A negative reduction means quadratic approximation was worse on average.
    """
    grouped = scenarios.groupby(group_columns, observed=True, sort=True)
    summary = grouped.agg(
        scenarios=("linear_abs_error", "size"),
        linear_mae=("linear_abs_error", "mean"),
        quadratic_mae=("quadratic_abs_error", "mean"),
        linear_median_error=("linear_abs_error", "median"),
        quadratic_median_error=("quadratic_abs_error", "median"),
        quadratic_better_pct=("quadratic_improved", "mean"),
    ).reset_index()

    ratio = np.divide(
        summary["quadratic_mae"].to_numpy(),
        summary["linear_mae"].to_numpy(),
        out=np.full(len(summary), np.nan),
        where=summary["linear_mae"].to_numpy() > 1e-12,
    )
    summary["mae_reduction_pct"] = (1 - ratio) * 100
    summary["quadratic_better_pct"] *= 100
    return summary


def make_report(overall, by_expiry, by_moneyness, snapshot):
    """Show accuracy comparisons by shock size, time and moneyness."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            "Mean absolute price error",
            "MAE reduction from Gamma by expiry",
            "MAE reduction from Gamma by log-moneyness distance |ln(K/F)|",
        ),
        vertical_spacing=0.12,
    )

    for column, label, color in (
        ("linear_mae", "First-order", "#e69f00"),
        ("quadratic_mae", "Second-order", "#009e73"),
    ):
        fig.add_trace(go.Scatter(
            x=overall["shock_size_pct"], y=overall[column], name=label,
            mode="lines+markers", line={"color": color, "width": 3},
        ), row=1, col=1)

    palettes = ["#17365d", "#5694cf", "#e69f00", "#009e73"]
    for row_number, table, group in (
        (2, by_expiry, "expiry_bucket"), (3, by_moneyness, "moneyness_bucket"),
    ):
        for index, (label, subset) in enumerate(table.groupby(group, observed=True, sort=True)):
            fig.add_trace(go.Scatter(
                x=subset["shock_size_pct"], y=subset["mae_reduction_pct"],
                name=str(label), mode="lines+markers",
                line={"color": palettes[index % len(palettes)], "width": 2},
                legendgroup=f"{row_number}-{label}",
            ), row=row_number, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="#9ca3af",
                      row=row_number, col=1)

    fig.update_yaxes(title_text="MAE ($/share)", row=1, col=1)
    fig.update_yaxes(title_text="MAE reduction (%)", row=2, col=1)
    fig.update_yaxes(title_text="MAE reduction (%)", row=3, col=1)
    for row_number in range(1, 4):
        fig.update_xaxes(title_text="Absolute stock price shock (%)",
                         row=row_number, col=1)
    fig.update_layout(
        title=f"VolatilityLab accuracy study | {snapshot.ticker} snapshot "
              f"{snapshot.timestamp} | simulated stock-price shocks",
        template="plotly_white", height=1100, hovermode="x unified",
        margin={"t": 110, "b": 65, "l": 80, "r": 30},
    )
    return fig


def synthetic_snapshot():
    """Create known-IV prices for an offline pipeline test, not research data."""
    spot, rate, dividend_yield = 100.0, 0.04, 0.01
    rows = []
    for time in (14 / 365, 60 / 365, 180 / 365):
        forward = spot * np.exp((rate - dividend_yield) * time)
        for strike in (85.0, 95.0, 100.0, 105.0, 115.0):
            option_type = "call" if strike >= forward else "put"
            sigma = .20 - .10 * np.log(strike / forward)
            rows.append({
                "T": time, "expiration": f"synthetic-{time:.4f}",
                "strike": strike, "option_type": option_type,
                "mid": bsm_price(spot, strike, time, rate, dividend_yield,
                                 sigma, option_type),
                "price_source": "synthetic",
            })

    return SimpleNamespace(
        spot=spot, rate=rate, div_yield=dividend_yield,
        ticker="SYNTHETIC", timestamp="offline test", options=pd.DataFrame(rows),
    )


def self_test():
    snapshot = synthetic_snapshot()
    scenarios = run_experiments(snapshot)
    assert len(scenarios) == 15 * 8
    assert (scenarios[["linear_abs_error", "quadratic_abs_error"]] >= 0).all().all()
    summary = summarize(scenarios, ["shock_size_pct"])
    assert len(summary) == 4
    assert summary["scenarios"].sum() == len(scenarios)
    for groups in (["expiry_bucket", "shock_size_pct"],
                   ["moneyness_bucket", "shock_size_pct"]):
        assert summarize(scenarios, groups)["scenarios"].sum() == len(scenarios)
    print("Offline synthetic experiment pipeline passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--snapshot", help="Saved CSV snapshot (with its JSON sidecar)")
    parser.add_argument("--shocks", nargs="+", type=float, default=DEFAULT_SHOCKS)
    parser.add_argument("--output-dir", default="output/experiment")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.snapshot:
        parser.error("Specify the existing market snapshot with --snapshot.")

    # Import the original data module only when loading a real snapshot.
    from data_loader import MarketSnapshot

    snapshot = MarketSnapshot.load(args.snapshot)
    scenarios = run_experiments(snapshot, args.shocks)

    overall = summarize(scenarios, ["shock_size_pct"])
    by_expiry = summarize(scenarios, ["expiry_bucket", "shock_size_pct"])
    by_moneyness = summarize(scenarios, ["moneyness_bucket", "shock_size_pct"])

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scenarios.to_csv(output / "scenarios.csv", index=False)
    overall.to_csv(output / "summary.csv", index=False)
    by_expiry.to_csv(output / "by_expiry.csv", index=False)
    by_moneyness.to_csv(output / "by_moneyness.csv", index=False)

    print(f"\nTotal contract/shock scenarios: {len(scenarios):,}")
    print(overall[["shock_size_pct", "scenarios", "linear_mae", "quadratic_mae",
                   "mae_reduction_pct", "quadratic_better_pct"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPrice-source labels for the base quotes:")
    print(scenarios["price_source"].value_counts().to_string())
    print("Results compare simulated Black–Scholes repricing, not observed future market prices.")

    if not args.no_plot:
        fig = make_report(overall, by_expiry, by_moneyness, snapshot)
        fig.write_html(output / "report.html")
        print(f"Interactive report saved to {(output / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
