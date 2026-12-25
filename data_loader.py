"""
data_loader.py
==============
Live option-chain ingestion and cleaning (SPY by default).

Pipeline
--------
1. Spot price ``S`` of the underlying.
2. Risk-free rate ``r`` (13-week T-bill, Yahoo symbol ``^IRX``) and dividend
   yield ``q`` (trailing 12 months of dividends / spot).
3. Option chains for several expirations, merged into one tidy DataFrame.
4. Liquidity filters, leaving only contracts whose prices you can trust.

Every later module (IV solver, Monte Carlo engine, Greeks) consumes the
``MarketSnapshot`` returned here. That way the market inputs are fetched once
and stay consistent across the whole project, and you can save a snapshot to
CSV and re-run everything offline on the same data.

Run directly to test it:
    python data_loader.py                 # fetch, clean, print a summary
    python data_loader.py --save          # ...and save to data/
    python data_loader.py --use-last-price   # evenings/weekends (see below)

A note on timing: Yahoo's bid/ask quotes are only reliable while the market
is open (9:30-16:00 New York time, Mon-Fri). Outside those hours many quotes
come back as 0, so most contracts fail the "has a real quote" filter. Use
``--use-last-price`` for after-hours testing, but treat that surface as rough.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

MARKET_TZ = "America/New_York"
SECONDS_PER_YEAR = 365.0 * 24 * 60 * 60   # ACT/365 calendar-time convention

# Fallbacks if Yahoo does not return a rate / dividend history.
# Update these occasionally so they stay close to current market levels.
DEFAULT_RATE = 0.04
DEFAULT_DIV_YIELD = 0.012


# ---------------------------------------------------------------------------
# Container for one consistent "photo" of the market
# ---------------------------------------------------------------------------
@dataclass
class MarketSnapshot:
    """All market inputs needed for pricing, captured at one moment.

    Attributes
    ----------
    ticker : str
        Underlying symbol, e.g. "SPY".
    spot : float
        Underlying price S.
    rate : float
        Continuously compounded risk-free rate r (0.04 means 4%).
    div_yield : float
        Continuous dividend yield q.
    timestamp : pd.Timestamp
        When the snapshot was taken (New York time).
    options : pd.DataFrame
        Cleaned option quotes, one row per contract. Key columns:
        option_type ("call"/"put"), expiration, T (years), strike, bid, ask,
        mid, volume, open_interest, rel_spread, moneyness (K/S).
    """

    ticker: str
    spot: float
    rate: float
    div_yield: float
    timestamp: pd.Timestamp
    options: pd.DataFrame

    def save(self, directory: str | Path = "data") -> Path:
        """Write the option table to CSV and the scalars to a JSON sidecar.

        Returns the CSV path; pass it to ``MarketSnapshot.load`` later.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{self.ticker}_{self.timestamp:%Y%m%d_%H%M}"
        csv_path = directory / f"{stem}.csv"
        self.options.to_csv(csv_path, index=False)
        meta = {
            "ticker": self.ticker,
            "spot": self.spot,
            "rate": self.rate,
            "div_yield": self.div_yield,
            "timestamp": self.timestamp.isoformat(),
        }
        csv_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return csv_path

    @classmethod
    def load(cls, csv_path: str | Path) -> "MarketSnapshot":
        """Rebuild a snapshot saved with ``save`` (no internet needed)."""
        csv_path = Path(csv_path)
        meta = json.loads(csv_path.with_suffix(".json").read_text())
        options = pd.read_csv(csv_path)
        return cls(
            ticker=meta["ticker"],
            spot=float(meta["spot"]),
            rate=float(meta["rate"]),
            div_yield=float(meta["div_yield"]),
            timestamp=pd.Timestamp(meta["timestamp"]),
            options=options,
        )


# ---------------------------------------------------------------------------
# Scalar market inputs: S, r, q
# ---------------------------------------------------------------------------
def fetch_spot(ticker: yf.Ticker) -> float:
    """Latest traded price of the underlying."""
    try:
        price = float(ticker.fast_info["lastPrice"])
        if np.isfinite(price) and price > 0:
            return price
    except Exception:
        pass  # fall back to the daily history below
    hist = ticker.history(period="5d", interval="1d")
    if hist.empty:
        raise RuntimeError("Could not fetch a spot price from Yahoo Finance.")
    return float(hist["Close"].dropna().iloc[-1])


def fetch_risk_free_rate(fallback: float = DEFAULT_RATE) -> float:
    """13-week T-bill yield from ``^IRX``, converted to continuous compounding.

    Yahoo quotes ^IRX in percent (4.25 means 4.25%). Black-Scholes discounts
    with e^(-rT), which assumes *continuous* compounding. Recall from calculus:

        lim_{n->inf} (1 + y/n)^n = e^y

    so an annual yield y matches the continuous rate r = ln(1 + y).
    """
    try:
        hist = yf.Ticker("^IRX").history(period="5d")
        y = float(hist["Close"].dropna().iloc[-1]) / 100.0
        if not 0.0 <= y < 0.25:
            raise ValueError(f"implausible T-bill yield {y:.4f}")
        return float(np.log1p(y))   # log1p(y) = ln(1 + y), accurate for small y
    except Exception as exc:
        print(f"  ! risk-free rate unavailable ({exc}); using fallback {fallback:.2%}")
        return fallback


def fetch_dividend_yield(ticker: yf.Ticker, spot: float,
                         fallback: float = DEFAULT_DIV_YIELD) -> float:
    """Trailing 12-month dividend yield, q = (sum of last year's dividends) / S.

    SPY actually pays four discrete dividends a year. Black-Scholes-Merton
    approximates them as a continuous yield q, which is accurate enough for
    an index ETF.
    """
    try:
        divs = ticker.dividends
        if divs.empty:
            raise ValueError("no dividend history")
        cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=365)
        q = float(divs[divs.index > cutoff].sum()) / spot
        if not 0.0 <= q < 0.10:
            raise ValueError(f"implausible dividend yield {q:.4f}")
        return q
    except Exception as exc:
        print(f"  ! dividend yield unavailable ({exc}); using fallback {fallback:.2%}")
        return fallback


# ---------------------------------------------------------------------------
# Option chains
# ---------------------------------------------------------------------------
def year_fraction_to_expiry(expiration: str, now: pd.Timestamp) -> float:
    """Time to expiry T in years, measured to 4:00 pm New York on expiry day.

    T is the "t" in every formula that follows, so precision matters most
    for short-dated options: one day is 1/365 = 0.0027 years.
    """
    expiry = pd.Timestamp(expiration).tz_localize(MARKET_TZ) + pd.Timedelta(hours=16)
    return (expiry - now).total_seconds() / SECONDS_PER_YEAR


def _pick_expirations(candidates: list[tuple[str, float]], n: int) -> list[tuple[str, float]]:
    """Choose about ``n`` expirations spaced *geometrically* in time.

    SPY lists an expiry almost every trading day in the short end, so picking
    every k-th one would cluster in the first few weeks. Geometric spacing
    (7, 12, 21, 36, 62 ... days) samples the short end finely, where the
    surface bends most, and the long end more coarsely.
    """
    if len(candidates) <= n:
        return candidates
    days = np.array([T * 365 for _, T in candidates])
    targets = np.geomspace(days.min(), days.max(), n)
    idx = sorted({int(np.argmin(np.abs(days - t))) for t in targets})
    return [candidates[i] for i in idx]


def fetch_raw_chain(ticker: yf.Ticker, now: pd.Timestamp, min_days: float = 7,
                    max_days: float = 400, max_expirations: int = 12,
                    pause: float = 0.3) -> pd.DataFrame:
    """Download calls and puts for up to ``max_expirations`` expiries.

    Options expiring within ``min_days`` are skipped: their prices are
    dominated by tiny, noisy time values and they make the surface spiky.
    ``pause`` waits briefly between requests so Yahoo is less likely to
    rate-limit you.
    """
    expirations = list(ticker.options)
    if not expirations:
        raise RuntimeError("Yahoo returned no expirations (possibly rate-limited); "
                           "wait a minute and try again.")

    candidates = []
    for exp in expirations:
        T = year_fraction_to_expiry(exp, now)
        if min_days <= T * 365 <= max_days:
            candidates.append((exp, T))
    chosen = _pick_expirations(candidates, max_expirations)
    print(f"  {len(expirations)} expirations listed; using {len(chosen)} "
          f"between {min_days:.0f} and {max_days:.0f} days")

    frames = []
    for exp, T in chosen:
        try:
            chain = ticker.option_chain(exp)
        except Exception as exc:
            print(f"  ! skipping {exp}: {exc}")
            continue
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            if df is None or df.empty:
                continue
            df = df.copy()
            df["option_type"] = kind
            df["expiration"] = exp
            df["T"] = T
            frames.append(df)
        time.sleep(pause)

    if not frames:
        raise RuntimeError("No option chains could be downloaded.")

    raw = pd.concat(frames, ignore_index=True).rename(columns={
        "contractSymbol": "contract",
        "lastPrice": "last_price",
        "openInterest": "open_interest",
        "impliedVolatility": "yf_iv",        # Yahoo's own IV, kept only for comparison
        "lastTradeDate": "last_trade",
    })
    cols = ["contract", "option_type", "expiration", "T", "strike", "bid", "ask",
            "last_price", "volume", "open_interest", "yf_iv", "last_trade"]
    return raw[[c for c in cols if c in raw.columns]]


def clean_chain(raw: pd.DataFrame, spot: float, min_volume: int = 1,
                min_open_interest: int = 10, max_rel_spread: float = 0.25,
                min_price: float = 0.05, moneyness_bounds: tuple[float, float] = (0.75, 1.25),
                use_last_price_if_no_quote: bool = False) -> pd.DataFrame:
    """Filter out illiquid contracts and compute mid-prices.

    Filters, applied in order (the console shows how many rows survive each):

    1. **Real quote**: bid > 0 and ask > bid. Mid = (bid + ask) / 2 is our
       estimate of the option's fair value.
    2. **Minimum price**: options quoted at a few cents have a tick size
       ($0.01) that is a big fraction of their value, so their IVs are noise.
    3. **Activity**: volume >= ``min_volume`` and open interest >=
       ``min_open_interest`` (this removes zero-volume / zero-OI contracts).
    4. **Tight spread**: (ask - bid) / mid <= ``max_rel_spread``. A wide
       spread means nobody agrees on the price, so the mid is unreliable.
    5. **Moneyness band**: keep strikes with K/S inside ``moneyness_bounds``.
       Very deep in/out-of-the-money strikes are rarely traded.

    If ``use_last_price_if_no_quote`` is True, contracts with no live quote
    fall back to their last traded price (useful after hours). Those rows are
    marked ``price_source == "last"`` and skip the spread filter.
    """
    df = raw.copy()
    for col in ("strike", "bid", "ask", "last_price", "volume", "open_interest"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[["volume", "open_interest"]] = df[["volume", "open_interest"]].fillna(0)
    df[["bid", "ask"]] = df[["bid", "ask"]].fillna(0)

    has_quote = (df["bid"] > 0) & (df["ask"] > df["bid"])
    df["mid"] = np.where(has_quote, 0.5 * (df["bid"] + df["ask"]), np.nan)
    df["price_source"] = np.where(has_quote, "mid", "none")
    if use_last_price_if_no_quote:
        fill = ~has_quote & (df["last_price"] > 0)
        df.loc[fill, "mid"] = df.loc[fill, "last_price"]
        df.loc[fill, "price_source"] = "last"
    df["rel_spread"] = np.where(has_quote, (df["ask"] - df["bid"]) / df["mid"], np.nan)
    df["moneyness"] = df["strike"] / spot

    def step(frame: pd.DataFrame, mask: pd.Series, label: str) -> pd.DataFrame:
        kept = frame[mask]
        print(f"    {label:<34} {len(frame):>6} -> {len(kept):>6}")
        return kept

    print("  Cleaning (rows before -> after):")
    df = step(df, df["mid"].notna(), "has a usable price")
    df = step(df, df["mid"] >= min_price, f"price >= ${min_price:.2f}")
    df = step(df, (df["volume"] >= min_volume) & (df["open_interest"] >= min_open_interest),
              f"volume >= {min_volume}, OI >= {min_open_interest}")
    spread_ok = (df["price_source"] == "last") | (df["rel_spread"] <= max_rel_spread)
    df = step(df, spread_ok, f"bid-ask spread <= {max_rel_spread:.0%} of mid")
    lo, hi = moneyness_bounds
    df = step(df, df["moneyness"].between(lo, hi), f"moneyness K/S in [{lo}, {hi}]")

    return df.sort_values(["T", "option_type", "strike"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# One-call entry point
# ---------------------------------------------------------------------------
def _market_is_open(now: pd.Timestamp) -> bool:
    """Rough check for regular trading hours (ignores market holidays)."""
    if now.weekday() >= 5:
        return False
    minutes = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= minutes <= 16 * 60


def load_market_snapshot(ticker_symbol: str = "SPY", max_expirations: int = 12,
                         min_days: float = 7, max_days: float = 400,
                         use_last_price_if_no_quote: bool = False,
                         **clean_kwargs) -> MarketSnapshot:
    """Fetch S, r, q and a cleaned option chain in one call.

    Extra keyword arguments (``min_volume``, ``max_rel_spread``, ...) are
    passed through to ``clean_chain``.
    """
    now = pd.Timestamp.now(tz=MARKET_TZ)
    print(f"Fetching {ticker_symbol} market data at {now:%Y-%m-%d %H:%M %Z}")
    if not _market_is_open(now) and not use_last_price_if_no_quote:
        print("  ! The market is closed, so bid/ask quotes may be missing. "
              "If few contracts survive, re-run with use_last_price_if_no_quote=True.")

    tk = yf.Ticker(ticker_symbol)
    spot = fetch_spot(tk)
    rate = fetch_risk_free_rate()
    q = fetch_dividend_yield(tk, spot)
    print(f"  spot S = {spot:.2f}   rate r = {rate:.3%}   dividend yield q = {q:.3%}")

    raw = fetch_raw_chain(tk, now, min_days=min_days, max_days=max_days,
                          max_expirations=max_expirations)
    options = clean_chain(raw, spot, use_last_price_if_no_quote=use_last_price_if_no_quote,
                          **clean_kwargs)
    if options.empty:
        raise RuntimeError("Every contract was filtered out. Try during market hours, "
                           "or loosen the filters / use the last-price fallback.")
    return MarketSnapshot(ticker_symbol, spot, rate, q, now, options)


def _summarize(snap: MarketSnapshot) -> None:
    """Print contracts per expiration so you can eyeball coverage."""
    summary = (snap.options
               .groupby(["expiration", "option_type"]).size()
               .unstack(fill_value=0))
    summary["days"] = (snap.options.groupby("expiration")["T"].first() * 365).round(1)
    print("\nContracts kept per expiration:")
    print(summary.to_string())
    print(f"\nTotal: {len(snap.options)} contracts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch and clean a live option chain.")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--max-expirations", type=int, default=12)
    parser.add_argument("--use-last-price", action="store_true",
                        help="fall back to last trade price when no live quote (after hours)")
    parser.add_argument("--save", action="store_true", help="save the snapshot to data/")
    args = parser.parse_args()

    snapshot = load_market_snapshot(args.ticker, max_expirations=args.max_expirations,
                                     use_last_price_if_no_quote=args.use_last_price)
    _summarize(snapshot)
    if args.save:
        print(f"Saved to {snapshot.save()}")
