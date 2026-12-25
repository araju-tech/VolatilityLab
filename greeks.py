"""VolatilityLab: option price sensitivities (the Greeks).

Delta and Gamma describe the first and second derivatives of option price
with respect to the stock price. Vega is the derivative with respect to
volatility. The module calculates these derivatives in two independent ways:
Black-Scholes formulas and central finite differences.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import exp, isfinite, log, sqrt

from scipy.stats import norm

from iv_surface import bsm_price


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float


def validate_inputs(spot, strike, time, rate, dividend_yield, volatility, option_type):
    """Check inputs before evaluating a pricing formula."""
    values = (spot, strike, time, rate, dividend_yield, volatility)
    if not all(isfinite(value) for value in values):
        raise ValueError("All numeric inputs must be finite.")
    if min(spot, strike, time, volatility) <= 0:
        raise ValueError("Spot, strike, time and volatility must be positive.")
    if option_type not in ("call", "put"):
        raise ValueError("Option type must be call or put.")


def analytical_greeks(spot, strike, time, rate, dividend_yield, volatility,
                      option_type="call"):
    """Compute the derivatives directly from the Black-Scholes formula.

    Vega is expressed per unit of volatility. Multiply it by 0.01 to get
    the approximate price change for a one-percentage-point change in IV.
    """
    validate_inputs(spot, strike, time, rate, dividend_yield, volatility,
                    option_type)

    root_time = sqrt(time)
    d1 = (
        log(spot / strike)
        + (rate - dividend_yield + volatility ** 2 / 2) * time
    ) / (volatility * root_time)
    discount = exp(-dividend_yield * time)

    # First derivative of price with respect to spot.
    call_delta = discount * norm.cdf(d1)
    delta = call_delta if option_type == "call" else call_delta - discount

    # Second derivative of price with respect to spot.
    gamma = discount * norm.pdf(d1) / (spot * volatility * root_time)

    # First derivative of price with respect to volatility.
    vega = spot * discount * norm.pdf(d1) * root_time

    return Greeks(float(delta), float(gamma), float(vega))


def numerical_greeks(spot, strike, time, rate, dividend_yield, volatility,
                     option_type="call", spot_step=None, vol_step=None):
    """Estimate derivatives using prices on either side of the base point.

    First derivative:  f'(x) ~= [f(x+h) - f(x-h)] / (2h)
    Second derivative: f''(x) ~= [f(x+h) - 2f(x) + f(x-h)] / h^2

    All other model inputs are held fixed for each derivative.
    """
    validate_inputs(spot, strike, time, rate, dividend_yield, volatility,
                    option_type)

    h = spot * 0.0001 if spot_step is None else spot_step
    k = min(0.0001, volatility * 0.01) if vol_step is None else vol_step
    if not (isfinite(h) and 0 < h < spot):
        raise ValueError("Spot step must be finite, positive and below spot.")
    if not (isfinite(k) and 0 < k < volatility):
        raise ValueError("Volatility step must be finite, positive and below IV.")

    def price(s, sigma):
        return float(bsm_price(s, strike, time, rate, dividend_yield, sigma,
                               option_type))

    base = price(spot, volatility)
    above = price(spot + h, volatility)
    below = price(spot - h, volatility)

    delta = (above - below) / (2 * h)
    gamma = (above - 2 * base + below) / (h ** 2)
    vega = (price(spot, volatility + k) - price(spot, volatility - k)) / (2 * k)

    return Greeks(delta, gamma, vega)


def print_comparison(analytical, numerical):
    """Display both methods using consistent units."""
    print(f"{'Greek':<18}{'Analytical':>16}{'Numerical':>16}{'Abs. error':>16}")
    for name, exact, estimate in (
        ("Delta", analytical.delta, numerical.delta),
        ("Gamma", analytical.gamma, numerical.gamma),
        ("Vega (1 vol pt)", analytical.vega / 100, numerical.vega / 100),
    ):
        print(f"{name:<18}{exact:>16.8f}{estimate:>16.8f}"
              f"{abs(exact - estimate):>16.2e}")


def self_test():
    """Test calls and puts across 72 combinations of strike, expiry and IV."""
    import math

    count = 0
    max_errors = {"delta": 0.0, "gamma": 0.0, "vega": 0.0}

    for option_type in ("call", "put"):
        for strike in (85.0, 95.0, 100.0, 110.0):
            for days in (14, 30, 180):
                for volatility in (0.15, 0.25, 0.40):
                    inputs = (100.0, strike, days / 365, 0.04, 0.01,
                              volatility, option_type)
                    exact = analytical_greeks(*inputs)
                    estimate = numerical_greeks(*inputs)
                    for name in max_errors:
                        expected = getattr(exact, name)
                        actual = getattr(estimate, name)
                        max_errors[name] = max(max_errors[name],
                                               abs(expected - actual))
                        assert math.isclose(expected, actual,
                                            rel_tol=1e-3, abs_tol=2e-6), (
                            name, inputs, expected, actual
                        )
                    count += 1

    call = analytical_greeks(100, 100, 30 / 365, .04, .01, .20, "call")
    put = analytical_greeks(100, 100, 30 / 365, .04, .01, .20, "put")
    assert math.isclose(call.delta - put.delta, exp(-.01 * 30 / 365))
    assert math.isclose(call.gamma, put.gamma)
    assert math.isclose(call.vega, put.vega)

    example = (100.0, 100.0, 30 / 365, 0.04, 0.01, 0.20, "call")
    print_comparison(analytical_greeks(*example), numerical_greeks(*example))
    print(f"\nValidated {count} scenarios.")
    for name, error in max_errors.items():
        print(f"Maximum absolute {name} error: {error:.3e}")
    print("All Greeks checks passed.")


def main():
    parser = argparse.ArgumentParser(description="Compare option price derivatives.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--days", type=float, default=30)
    parser.add_argument("--rate", type=float, default=0.04,
                        help="Continuous risk-free rate as a decimal")
    parser.add_argument("--div-yield", type=float, default=0.01,
                        help="Continuous dividend yield as a decimal")
    parser.add_argument("--vol", type=float, default=0.20,
                        help="Annualized volatility as a decimal")
    parser.add_argument("--option-type", choices=("call", "put"), default="call")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    inputs = (args.spot, args.strike, args.days / 365, args.rate,
              args.div_yield, args.vol, args.option_type)
    try:
        exact = analytical_greeks(*inputs)
        estimate = numerical_greeks(*inputs)
    except ValueError as error:
        parser.error(str(error))

    print(f"Model {args.option_type} price: $"
          f"{bsm_price(*inputs):.4f} per underlying share")
    print_comparison(exact, estimate)


if __name__ == "__main__":
    main()
