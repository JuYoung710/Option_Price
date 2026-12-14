"""몬테카를로 검증: 폐쇄해 대비 불편성과 1/sqrt(N)의 오차 감소 속도를 확인한다."""

import math

import numpy as np
import pytest
from scipy.stats import norm

from option_pricer import black_scholes_price, monte_carlo_price, synthetic_forward

ATM = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.2)


def test_same_seed_is_reproducible_and_interval_matches_the_normal_quantile():
    first = monte_carlo_price(**ATM, option="call", n_paths=20_000, seed=42)
    second = monte_carlo_price(**ATM, option="call", n_paths=20_000, seed=42)
    assert first.price == second.price
    assert first.standard_error == second.standard_error
    z = float(norm.ppf(0.975))
    assert first.ci_high - first.price == pytest.approx(z * first.standard_error, rel=0, abs=1e-12)
    assert first.price - first.ci_low == pytest.approx(z * first.standard_error, rel=0, abs=1e-12)
    assert first.n_pairs == 10_000
    assert first.antithetic is True
    assert first.contains(first.price)


def test_confidence_interval_contains_the_black_scholes_price():
    # 시드를 고정하고 큰 표본을 쓴다. 신뢰구간은 표본오차만 나타낸다.
    for option in ("call", "put"):
        closed = black_scholes_price(**ATM, option=option)
        estimate = monte_carlo_price(**ATM, option=option, n_paths=200_000, seed=42)
        assert estimate.standard_error < 0.08
        assert estimate.contains(closed.price), (
            f"{option}: BS {closed.price} outside "
            f"[{estimate.ci_low}, {estimate.ci_high}]"
        )


def test_mean_over_seeds_is_consistent_with_an_unbiased_estimator():
    closed = black_scholes_price(**ATM, option="call").price
    prices = [
        monte_carlo_price(**ATM, option="call", n_paths=20_000, seed=seed).price
        for seed in range(30)
    ]
    mean = float(np.mean(prices))
    standard_error = float(np.std(prices, ddof=1) / math.sqrt(len(prices)))
    assert abs(mean - closed) <= 3.0 * standard_error


def test_standard_error_shrinks_like_inverse_sqrt_n():
    path_counts = (8_000, 32_000, 128_000)
    errors = [
        monte_carlo_price(**ATM, option="call", n_paths=n, seed=123).standard_error
        for n in path_counts
    ]
    assert errors[0] > errors[1] > errors[2]
    scaled = [error * math.sqrt(n) for error, n in zip(errors, path_counts)]
    assert max(scaled) / min(scaled) < 1.25

    # 경로 수 N을 4배로 늘리면 표준오차는 약 절반이 되어야 한다.
    assert errors[1] / errors[0] == pytest.approx(0.5, rel=0.15)
    assert errors[2] / errors[1] == pytest.approx(0.5, rel=0.15)


def test_mean_absolute_error_tracks_inverse_sqrt_n():
    path_counts = [2**k for k in range(10, 16)]
    mean_abs = []
    for n_paths in path_counts:
        gaps = []
        for seed in range(12):
            estimate = monte_carlo_price(**ATM, option="put", n_paths=n_paths, seed=seed)
            closed = black_scholes_price(**ATM, option="put").price
            gaps.append(abs(estimate.price - closed))
        mean_abs.append(float(np.mean(gaps)))

    slope = float(np.polyfit(np.log(path_counts), np.log(mean_abs), 1)[0])
    assert -0.75 <= slope <= -0.30


def test_call_minus_put_stays_near_parity_on_shared_seeds():
    parity = synthetic_forward(ATM["spot"], ATM["strike"], ATM["maturity"], ATM["rate"])
    call = monte_carlo_price(**ATM, option="call", n_paths=80_000, seed=7)
    put = monte_carlo_price(**ATM, option="put", n_paths=80_000, seed=7)
    # 시드와 경로 수가 같으면 같은 정규 난수를 쓴다. 할인을 빠뜨리면
    # 이 차이는 소수점 아래의 작은 값이 아니라 약 K * (1 - e^{-rT}) ≈ 4.9만큼 달라진다.
    assert call.price - put.price == pytest.approx(parity, abs=0.05)


def test_antithetic_variates_cut_the_standard_error():
    kwargs = dict(**ATM, option="call", n_paths=40_000)
    antithetic = [
        monte_carlo_price(**kwargs, seed=seed, antithetic=True).standard_error
        for seed in range(6)
    ]
    plain = [
        monte_carlo_price(**kwargs, seed=seed, antithetic=False).standard_error
        for seed in range(6)
    ]
    assert float(np.mean(antithetic)) < 0.85 * float(np.mean(plain))


def test_zero_variance_monte_carlo_matches_the_closed_form_exactly():
    for option in ("call", "put"):
        for maturity, volatility in ((0.0, 0.2), (1.0, 0.0)):
            closed = black_scholes_price(120.0, 100.0, maturity, 0.05, volatility, option)
            estimate = monte_carlo_price(
                120.0,
                100.0,
                maturity,
                0.05,
                volatility,
                option,
                n_paths=1_000,
                seed=1,
            )
            assert estimate.price == pytest.approx(closed.price, abs=1e-12)
            assert estimate.standard_error == 0.0
            assert estimate.ci_low == estimate.price
            assert estimate.ci_high == estimate.price


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_paths=3, antithetic=True),
        dict(n_paths=2, antithetic=True),
        dict(n_paths=1, antithetic=False),
        dict(n_paths=True, antithetic=False),
        dict(seed=1.5),
        dict(confidence=0.0),
        dict(confidence=1.0),
        dict(antithetic=1),
    ],
)
def test_rejects_bad_simulation_settings(kwargs):
    with pytest.raises(ValueError):
        monte_carlo_price(**ATM, option="call", **kwargs)