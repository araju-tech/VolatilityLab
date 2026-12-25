"""VolatilityLab: an interactive calculus-based option pricing dashboard.

Start from the project directory: python -m streamlit run app.py
All market data is read from saved snapshots; the dashboard never places
trades or fetches market data on its own.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import MarketSnapshot
from experiments import run_experiments, summarize
from greeks import analytical_greeks
from iv_surface import (
    atm_term_structure, bsm_price, build_surface, compute_implied_vols, plot_surface,
)
from taylor_pricing import make_plot, price_approximations


BASE_DIR = Path(__file__).resolve().parent
NAVY = "#17365d"
GREEN = "#009e73"
ORANGE = "#e69f00"

st.set_page_config(
    page_title="VolatilityLab | Calculus & Finance",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1360px; padding-top: 2.5rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        border: 1px solid rgba(120, 135, 150, .25);
        border-radius: 10px;
        padding: 15px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_snapshot(path, revision):
    """Read the chosen snapshot; revision invalidates cache after file changes."""
    return MarketSnapshot.load(path)


@st.cache_data(show_spinner="Calculating implied volatilities...")
def surface_data(path, revision):
    snapshot = load_snapshot(path, revision)
    iv = compute_implied_vols(snapshot)
    grid = build_surface(iv, snapshot.spot)
    return iv, grid


@st.cache_data(show_spinner="Running the contract-level accuracy experiment...")
def study_data(path, revision):
    snapshot = load_snapshot(path, revision)
    scenarios = run_experiments(snapshot)
    return (
        scenarios,
        summarize(scenarios, ["shock_size_pct"]),
        summarize(scenarios, ["expiry_bucket", "shock_size_pct"]),
        summarize(scenarios, ["moneyness_bucket", "shock_size_pct"]),
    )


def snapshot_revision(path):
    """Include both data and metadata revisions in the cache key."""
    return (path.stat().st_mtime_ns, path.with_suffix(".json").stat().st_mtime_ns)


def clean_layout(fig, height=450):
    fig.update_layout(
        template="plotly_white", height=height, autosize=True, width=None,
        margin={"l": 55, "r": 30, "t": 55, "b": 60},
        legend={"orientation": "h", "y": -0.18},
    )
    return fig


def show_surface(snapshot, path, revision):
    st.header("Implied volatility surface")
    st.caption("Option prices converted to implied volatility using Black–Scholes root-finding.")

    try:
        iv, grid = surface_data(path, revision)
    except (ValueError, RuntimeError) as error:
        st.error(f"Could not construct the surface: {error}")
        return

    cells = st.columns(4)
    cells[0].metric("Underlying price", f"${snapshot.spot:,.2f}")
    cells[1].metric("Input contracts", f"{len(snapshot.options):,}")
    cells[2].metric("Valid OTM IVs", f"{len(iv):,}")
    cells[3].metric("Expirations", f"{iv['expiration'].nunique()}")

    show_points = st.checkbox("Show individual contract IVs", value=True)
    fig = plot_surface(*grid, iv, snapshot, show_points=show_points)
    if snapshot.ticker == "DEMO":
        fig.for_each_trace(lambda trace: trace.update(name="Synthetic IVs") if trace.name == "Market IVs" else None)
    fig.update_layout(
        title=f"{snapshot.ticker} | Strike relative to spot × time to expiry",
        height=650, autosize=True, width=None,
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
    )
    st.plotly_chart(fig, width="stretch")

    term_structure = atm_term_structure(iv)
    if not term_structure.empty:
        st.subheader("At-the-money term structure")
        term = go.Figure(go.Scatter(
            x=term_structure["days"], y=term_structure["atm_iv_%"],
            mode="lines+markers", line={"color": NAVY, "width": 3},
        ))
        term.update_xaxes(title="Days to expiration")
        term.update_yaxes(title="At-the-money IV (%)")
        st.plotly_chart(clean_layout(term, 350), width="stretch")

    st.info(
        "The surface interpolates the implied volatilities of listed contracts. "
        "It is not a forecast of future market direction or realized volatility."
    )


def show_taylor(snapshot):
    st.header("Taylor series pricing lab")
    st.caption("Hold volatility, time, interest rates and dividends fixed while changing spot.")

    top = st.columns(4)
    spot = top[0].number_input("Base spot ($)", min_value=0.01,
                              value=float(snapshot.spot), step=1.0)
    strike = top[1].number_input("Strike ($)", min_value=0.01,
                                value=float(round(snapshot.spot)), step=1.0)
    days = top[2].number_input("Days to expiry", min_value=1.0, max_value=730.0,
                              value=30.0, step=1.0)
    option_type = top[3].selectbox("Option type", ["call", "put"], format_func=str.title)

    bottom = st.columns(4)
    vol_pct = bottom[0].number_input("Implied volatility (%)", min_value=0.1,
                                    max_value=300.0, value=20.0, step=0.5)
    rate_pct = bottom[1].number_input("Risk-free rate (%)", min_value=-20.0,
                                     max_value=100.0, value=float(snapshot.rate * 100),
                                     step=0.1)
    div_pct = bottom[2].number_input("Dividend yield (%)", min_value=0.0,
                                    max_value=100.0, value=float(snapshot.div_yield * 100),
                                    step=0.1)
    shock_range = bottom[3].slider("Chart range (±%)", 1, 25, 10)

    time, rate, dividend, vol = days / 365, rate_pct / 100, div_pct / 100, vol_pct / 100
    inputs = (spot, strike, time, rate, dividend, vol, option_type)
    greeks = analytical_greeks(*inputs)
    base_price = float(bsm_price(*inputs))

    metrics = st.columns(4)
    metrics[0].metric("Model price / share", f"${base_price:,.4f}")
    metrics[1].metric("Delta", f"{greeks.delta:.4f}")
    metrics[2].metric("Gamma", f"{greeks.gamma:.6f}")
    metrics[3].metric("Vega / 1 vol point", f"${greeks.vega / 100:.4f}")

    st.latex(r"V(S+h)\approx V(S)+\Delta h+\frac{\Gamma h^2}{2}")

    spots = spot * (1 + np.linspace(-shock_range, shock_range, 81) / 100)
    results = price_approximations(*inputs, spots)
    fig = make_plot(results, spot, strike, days, vol, option_type)
    fig.update_layout(height=700, autosize=True, width=None)
    st.plotly_chart(fig, width="stretch")

    selected_shock = st.slider("Inspect a specific stock-price move (%)",
                              -float(shock_range), float(shock_range),
                              min(3.0, float(shock_range)), step=0.25)
    row = price_approximations(
        *inputs, [spot * (1 + selected_shock / 100)]
    ).iloc[0]
    table = pd.DataFrame({
        "Method": ["Full Black–Scholes repricing", "First-order Taylor",
                   "Second-order Taylor"],
        "Model price ($/share)": [row.reference_price, row.linear_price, row.quadratic_price],
        "Absolute error ($/share)": [0.0, row.linear_abs_error, row.quadratic_abs_error],
    })
    st.dataframe(table.round(4), width="stretch", hide_index=True)

    if row.linear_abs_error > 1e-12:
        reduction = 100 * (1 - row.quadratic_abs_error / row.linear_abs_error)
        if reduction >= 0:
            st.success(f"At this shock, the quadratic approximation has {reduction:.1f}% less absolute error.")
        else:
            st.warning(f"At this shock, the quadratic approximation has {-reduction:.1f}% more absolute error.")
    else:
        st.caption("At the expansion point, both approximations match the reference price.")


def error_figure(overall):
    fig = go.Figure()
    for column, label, color in (
        ("linear_mae", "First order", ORANGE),
        ("quadratic_mae", "Second order", GREEN),
    ):
        fig.add_trace(go.Scatter(
            x=overall["shock_size_pct"], y=overall[column], name=label,
            mode="lines+markers", line={"color": color, "width": 3},
        ))
    fig.update_xaxes(title="Absolute stock-price shock (%)")
    fig.update_yaxes(title="MAE ($/share)")
    return clean_layout(fig)


def cohort_figure(table, label_column, axis_title):
    colors = [NAVY, "#5694cf", ORANGE, GREEN]
    fig = go.Figure()
    for index, (label, rows) in enumerate(table.groupby(label_column, observed=True, sort=True)):
        fig.add_trace(go.Scatter(
            x=rows["shock_size_pct"], y=rows["mae_reduction_pct"],
            name=str(label), mode="lines+markers",
            line={"color": colors[index % len(colors)], "width": 2},
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="#a0a0a0")
    fig.update_xaxes(title="Absolute stock-price shock (%)")
    fig.update_yaxes(title=axis_title)
    return clean_layout(fig)


def show_study(snapshot, path, revision):
    st.header("Accuracy study")
    st.caption("Contract-level IV inputs; symmetric simulated stock-price shocks of 1%, 3%, 5% and 10%.")

    scenarios, overall, by_expiry, by_moneyness = study_data(path, revision)
    small = overall.iloc[0]
    large = overall.iloc[-1]
    metrics = st.columns(4)
    metrics[0].metric("Contract count", f"{len(scenarios)//8:,}")
    metrics[1].metric("Model scenarios", f"{len(scenarios):,}")
    metrics[2].metric("MAE reduction | ±1%", f"{small.mae_reduction_pct:.1f}%")
    metrics[3].metric("MAE reduction | ±10%", f"{large.mae_reduction_pct:.1f}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Mean absolute price error")
        st.plotly_chart(error_figure(overall), width="stretch")
    with right:
        st.subheader("How often quadratic is better")
        fig = go.Figure(go.Bar(
            x=overall["shock_size_pct"].astype(str) + "%",
            y=overall["quadratic_better_pct"],
            marker_color=GREEN,
            text=[f"{value:.1f}%" for value in overall["quadratic_better_pct"]],
            textposition="outside", cliponaxis=False,
        ))
        fig.update_yaxes(title="Scenarios (%)", range=[0, 108])
        fig.update_xaxes(title="Absolute stock-price shock")
        st.plotly_chart(clean_layout(fig), width="stretch")

    st.subheader("Where does the approximation break down?")
    expiry_tab, moneyness_tab = st.tabs(["By expiration", "By moneyness"])
    with expiry_tab:
        st.plotly_chart(cohort_figure(by_expiry, "expiry_bucket", "MAE reduction (%)"),
                        width="stretch")
    with moneyness_tab:
        st.caption("Groups use absolute log-forward-moneyness: |ln(K/F)|.")
        st.plotly_chart(cohort_figure(by_moneyness, "moneyness_bucket",
                                    "MAE reduction (%)"), width="stretch")

    st.subheader("Numerical results")
    table = overall[["shock_size_pct", "scenarios", "linear_mae", "quadratic_mae",
                     "mae_reduction_pct", "quadratic_better_pct"]].rename(columns={
        "shock_size_pct": "Shock (%)", "scenarios": "Scenarios", "linear_mae": "Linear MAE",
        "quadratic_mae": "Quadratic MAE", "mae_reduction_pct": "MAE reduction (%)",
        "quadratic_better_pct": "Quadratic better (%)",
    })
    st.dataframe(table.round(4), width="stretch", hide_index=True)
    st.download_button("Download study summary (CSV)", overall.to_csv(index=False),
                       "volatilitylab_study_summary.csv", "text/csv")
    st.caption(
        "Each contract/shock pair has equal weight. MAE measures agreement with full "
        "Black–Scholes repricing, not future market prices."
    )


def main():
    st.sidebar.title("VolatilityLab")
    page = st.sidebar.radio("Explore", ["Market surface", "Taylor lab", "Accuracy study"])

    snapshots = sorted(
        (path for path in (BASE_DIR / "data").glob("*.csv")
         if path.with_suffix(".json").is_file()),
        reverse=True,
    )
    snapshots.extend(sorted(
        path for path in (BASE_DIR / "demo").glob("*.csv")
        if path.with_suffix(".json").is_file()
    ))
    if not snapshots:
        st.title("VolatilityLab")
        st.warning("No saved option-chain snapshots were found.")
        st.code("python iv_surface.py --save-snapshot", language="bash")
        st.caption("Run this during regular market hours, then reopen the dashboard.")
        return

    path = st.sidebar.selectbox("Dataset", snapshots,
                                format_func=lambda item: "Synthetic teaching demo" if item.parent.name == "demo" else item.stem)
    revision = snapshot_revision(path)
    try:
        snapshot = load_snapshot(str(path), revision)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not read the selected market snapshot: {error}")
        return

    synthetic = path.parent.name == "demo"
    if synthetic:
        st.sidebar.caption("Fictional option prices generated by the Black–Scholes model.")
    else:
        st.sidebar.caption(f"{snapshot.ticker} · {snapshot.timestamp:%Y-%m-%d %H:%M %Z}")
        st.sidebar.caption("Saved quotes may be delayed or stale, especially outside market hours.")

    st.title("VolatilityLab")
    st.caption("A calculus-based investigation of option pricing and financial risk.")
    if synthetic:
        st.info("Synthetic teaching demo — not real market quotes. Results on this page differ from the preliminary SPY study documented in the README.")
    st.divider()

    if page == "Market surface":
        show_surface(snapshot, str(path), revision)
    elif page == "Taylor lab":
        show_taylor(snapshot)
    else:
        show_study(snapshot, str(path), revision)

    st.divider()
    st.caption(
        "Educational model. Black–Scholes assumes European exercise and fixed volatility; "
        "SPY options are American-style. Simulated repricing is not an investment forecast."
    )


if __name__ == "__main__":
    main()
