"""Reproducible, fictional option-chain example; no market data is fetched."""
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import MarketSnapshot, year_fraction_to_expiry
from iv_surface import bsm_price


def main():
    spot, rate, dividend = 100.0, 0.04, 0.01
    # Fixed fictional valuation date, to make every run reproducible.
    timestamp = pd.Timestamp("2026-01-02 16:00", tz="America/New_York")
    rows = []
    for days in (14, 30, 60, 90, 180, 365):
        expiration = (timestamp + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        time = year_fraction_to_expiry(expiration, timestamp)
        forward = spot * np.exp((rate - dividend) * time)
        for strike in range(76, 126, 2):
            m = np.log(strike / forward)
            # Illustrative skew and term structure, not calibrated to a real asset.
            sigma = 0.16 + 0.035 * np.sqrt(time) - 0.22 * m + 0.65 * m**2
            kind = "put" if strike < forward else "call"
            price = float(bsm_price(spot, strike, time, rate, dividend, sigma, kind))
            if price < 0.0001:
                continue
            rows.append({
                "contract": f"DEMO-{expiration}-{kind}-{strike}",
                "option_type": kind, "expiration": expiration, "T": time,
                "strike": strike, "mid": price, "moneyness": strike / spot,
                "price_source": "synthetic", "synthetic_iv": sigma,
            })
    sample = MarketSnapshot("DEMO", spot, rate, dividend, timestamp, pd.DataFrame(rows))
    path = sample.save(Path(__file__).resolve().parent / "demo")
    print(f"Wrote {len(rows)} fictional option contracts to {path}")


if __name__ == "__main__":
    main()
