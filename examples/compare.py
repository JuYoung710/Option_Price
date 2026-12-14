#!/usr/bin/env python3
"""블랙-숄즈, 몬테카를로, QuantLib, 크랭크-니콜슨 가격을 출력한다.

기본 입력: S = 100, K = 100, T = 1, r = 0.05, sigma = 0.2, q = 0."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy
import scipy
import QuantLib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from option_pricer import (  # noqa: E402
    black_scholes_price,
    finite_difference_price,
    monte_carlo_price,
    quantlib_engine_price,
    quantlib_price,
    synthetic_forward,
)


def main() -> None:
    args = _parse_args()
    market = dict(
        spot=args.spot,
        strike=args.strike,
        maturity=args.maturity,
        rate=args.rate,
        volatility=args.volatility,
    )
    call_bs = black_scholes_price(**market, option="call")
    put_bs = black_scholes_price(**market, option="put")
    call_ql = quantlib_price(**market, option="call")
    put_ql = quantlib_price(**market, option="put")
    call_mc = monte_carlo_price(**market, option="call", n_paths=args.paths, seed=args.seed)
    put_mc = monte_carlo_price(**market, option="put", n_paths=args.paths, seed=args.seed)
    call_plain = monte_carlo_price(
        **market, option="call", n_paths=args.paths, seed=args.seed, antithetic=False
    )
    put_plain = monte_carlo_price(
        **market, option="put", n_paths=args.paths, seed=args.seed, antithetic=False
    )
    call_fd = finite_difference_price(**market, option="call", n_spot=args.fd_spots, n_time=args.fd_steps)
    put_fd = finite_difference_price(**market, option="put", n_spot=args.fd_spots, n_time=args.fd_steps)

    print("European call / put, dividend yield q = 0")
    print(
        f"S = {args.spot:g}   K = {args.strike:g}   T = {args.maturity:g}   "
        f"r = {args.rate:g}   sigma = {args.volatility:g}"
    )
    print(
        f"Monte Carlo: {args.paths:,} paths "
        f"({call_mc.n_pairs:,} antithetic pairs), seed {args.seed}, 95% CI"
    )
    print(
        f"Finite difference: {call_fd.scheme}, {call_fd.n_spot} spot steps x "
        f"{call_fd.n_time} time steps, S_max = {call_fd.spot_max:g}"
    )
    print()
    print(f"{'':<22} {'call':>16} {'put':>16}")
    print(_row("Black-Scholes", call_bs.price, put_bs.price))
    print(_row("QuantLib Black", call_ql.price, put_ql.price))
    _print_engine(market)
    print(_row("Monte Carlo", call_mc.price, put_mc.price))
    print(_row("Crank-Nicolson", call_fd.price, put_fd.price))
    print(_row("95% CI low", call_mc.ci_low, put_mc.ci_low))
    print(_row("95% CI high", call_mc.ci_high, put_mc.ci_high))
    print(_row("std. error", call_mc.standard_error, put_mc.standard_error, digits=8))
    print()
    print(
        f"|Black-Scholes - QuantLib|   call {_sci(call_bs.price - call_ql.price)}"
        f"    put {_sci(put_bs.price - put_ql.price)}"
    )
    print(
        f"|Crank-Nicolson - BS|        call {_sci(call_fd.price - call_bs.price)}"
        f"    put {_sci(put_fd.price - put_bs.price)}"
    )
    print(
        f"|Crank-Nicolson - QuantLib|  call {_sci(call_fd.price - call_ql.price)}"
        f"    put {_sci(put_fd.price - put_ql.price)}"
    )
    print(
        f"Black-Scholes inside 95% CI   call {_yes(call_mc.contains(call_bs.price))}"
        f"    put {_yes(put_mc.contains(put_bs.price))}"
    )
    parity = synthetic_forward(args.spot, args.strike, args.maturity, args.rate)
    print(f"call - put, Black-Scholes     {call_bs.price - put_bs.price:.8f}")
    print(f"S - K exp(-r T)               {parity:.8f}")
    print(f"call - put, Monte Carlo       {call_mc.price - put_mc.price:.8f}")
    print()
    print("Greeks. Vega is dV/dsigma and rho is dV/dr, not per percentage point.")
    print(f"{'':<22} {'call BS':>16} {'call QL':>16} {'put BS':>16} {'put QL':>16}")
    print(_greek("delta", call_bs.delta, call_ql.delta, put_bs.delta, put_ql.delta))
    print(_greek("gamma", call_bs.gamma, call_ql.gamma, put_bs.gamma, put_ql.gamma))
    print(_greek("vega", call_bs.vega, call_ql.vega, put_bs.vega, put_ql.vega))
    print(_greek("rho", call_bs.rho, call_ql.rho, put_bs.rho, put_ql.rho))
    print()
    print("Standard error with the same path count and seed, plain normals vs antithetic:")
    print(_row("plain MC std. error", call_plain.standard_error, put_plain.standard_error))
    print(_row("antithetic std. error", call_mc.standard_error, put_mc.standard_error))
    print()
    print(
        f"Python {sys.version.split()[0]}, NumPy {numpy.__version__}, "
        f"SciPy {scipy.__version__}, QuantLib {QuantLib.__version__}"
    )


def _print_engine(market: dict) -> None:
    try:
        call = quantlib_engine_price(**market, option="call")
        put = quantlib_engine_price(**market, option="put")
    except ValueError as exc:
        print(f"{'QL engine':<22} skipped ({exc})")
        return
    print(_row("QL analytic engine", call.price, put.price))


def _row(label: str, call: float, put: float, digits: int = 8) -> str:
    return f"{label:<22} {call:>16.{digits}f} {put:>16.{digits}f}"


def _greek(label: str, *values: float) -> str:
    cells = " ".join(f"{value:>16.8f}" for value in values)
    return f"{label:<22} {cells}"


def _sci(value: float) -> str:
    return f"{value:.2e}"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--maturity", type=float, default=1.0)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--volatility", type=float, default=0.2)
    parser.add_argument("--paths", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fd-spots", type=int, default=400)
    parser.add_argument("--fd-steps", type=int, default=400)
    return parser.parse_args()


if __name__ == "__main__":
    main()