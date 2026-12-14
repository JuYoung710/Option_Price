#!/usr/bin/env python3
"""경로 수에 따른 몬테카를로 절대오차와 1/sqrt(N) 기준선을 그린다.

점 하나는 시드 하나의 결과이고, 실선은 시드별 절대오차의 평균이다.
점선은 ``c / sqrt(N)``이며, 평균 절대오차들의 기하평균에 맞춰 ``c``를 정한다.
이는 수렴 속도의 모양을 비교하는 기준선이며, 별도의 가격 모형은 아니다.
출력하는 기울기는 log(N)에 대한 log(평균 절대오차)의 최소제곱 기울기다.
몬테카를로 표준오차는 ``N^{-1/2}``에 비례하므로 기준 기울기는 -0.5다."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from option_pricer import black_scholes_price, monte_carlo_price  # noqa: E402

MARKET = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.2)


def main() -> None:
    args = _parse_args()
    if args.max_power < args.min_power:
        raise SystemExit("max-power must be at least min-power")
    if args.seeds < 1:
        raise SystemExit("seeds must be positive")

    path_counts = [2**power for power in range(args.min_power, args.max_power + 1)]
    if path_counts[0] < 4:
        raise SystemExit("min-power must be at least 2 so each sample has 4 paths")

    closed = black_scholes_price(**MARKET, option="call").price
    errors = np.empty((args.seeds, len(path_counts)), dtype=float)
    for seed in range(args.seeds):
        for index, n_paths in enumerate(path_counts):
            estimate = monte_carlo_price(
                **MARKET, option="call", n_paths=n_paths, seed=seed
            )
            errors[seed, index] = abs(estimate.price - closed)

    mean_abs = errors.mean(axis=0)
    log_n = np.log(path_counts)
    slope = float(np.polyfit(log_n, np.log(mean_abs), 1)[0])
    scale = float(np.exp(np.mean(np.log(mean_abs) + 0.5 * log_n)))
    reference = scale / np.sqrt(path_counts)

    _draw(path_counts, errors, mean_abs, reference, slope, args.seeds, args.output)

    print(f"{'paths':>10} {'mean |error|':>16} {'c/sqrt(N)':>16}")
    for n_paths, mean_error, guide in zip(path_counts, mean_abs, reference):
        print(f"{n_paths:10d} {mean_error:16.6f} {guide:16.6f}")
    print(f"slope={slope:.4f}")
    print(f"reference_scale={scale:.6f}")
    print(f"saved {args.output}")


def _draw(path_counts, errors, mean_abs, reference, slope, n_seeds, output: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": ":",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    for seed in range(errors.shape[0]):
        ax.plot(
            path_counts,
            errors[seed],
            linestyle="none",
            marker="o",
            markersize=3.4,
            color="#8aa8c2",
            alpha=0.55,
            label="one seed" if seed == 0 else None,
        )
    ax.plot(
        path_counts,
        mean_abs,
        color="#14344c",
        marker="o",
        markersize=5.5,
        linewidth=1.7,
        label=f"mean absolute error ({n_seeds} seeds)",
    )
    ax.plot(
        path_counts,
        reference,
        color="#c44900",
        linestyle="--",
        linewidth=1.6,
        label=r"$c\,N^{-1/2}$",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Number of paths  N")
    ax.set_ylabel(r"Absolute error   $|\hat{V} - V_{\mathrm{BS}}|$")
    ax.set_title(
        "Antithetic Monte Carlo convergence, European call\n"
        r"S = 100,  K = 100,  T = 1,  r = 0.05,  $\sigma$ = 0.2,  q = 0"
    )
    ax.legend(loc="lower left")
    ax.text(
        0.98,
        0.96,
        f"slope of the mean: {slope:.2f}\nreference slope: −0.50",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#333333",
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "plots" / "mc_convergence.png",
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--min-power", type=int, default=8)
    parser.add_argument("--max-power", type=int, default=17)
    return parser.parse_args()


if __name__ == "__main__":
    main()