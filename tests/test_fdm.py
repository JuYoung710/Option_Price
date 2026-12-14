"""크랭크-니콜슨 가격을 폐쇄해와 비교하고 격자를 세분화했을 때의 오차를 확인한다."""

import pytest

from option_pricer import (
    black_scholes_price,
    finite_difference_price,
    quantlib_price,
    synthetic_forward,
)

ATM = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.2)
OTHERS = (
    (100.0, 120.0, 0.75, 0.01, 0.35),
    (80.0, 100.0, 2.0, 0.08, 0.15),
    (50.0, 40.0, 0.25, -0.005, 0.5),
    (130.0, 90.0, 0.1, 0.0, 0.12),
)


def _gap(option: str, n: int, spot_max: float = 400.0) -> float:
    closed = black_scholes_price(**ATM, option=option).price
    finite = finite_difference_price(
        **ATM,
        option=option,
        n_spot=n,
        n_time=n,
        spot_max=spot_max,
    )
    assert finite.scheme == "crank-nicolson"
    assert finite.spot_max == spot_max
    return finite.price - closed


def test_standard_case_matches_black_scholes_and_quantlib():
    # 주가 범위 [0, 400]을 400칸, 시간도 400칸으로 나눈다. S=100은 격자점에 놓인다.
    for option in ("call", "put"):
        closed = black_scholes_price(**ATM, option=option)
        reference = quantlib_price(**ATM, option=option)
        finite = finite_difference_price(**ATM, option=option, n_spot=400, n_time=400, spot_max=400.0)
        gap_bs = abs(finite.price - closed.price)
        gap_ql = abs(finite.price - reference.price)
        assert gap_bs < 3e-3
        assert gap_ql < 3e-3
        assert abs(gap_bs - gap_ql) < 1e-9


def test_refining_the_grid_cuts_the_error_by_about_four():
    for option in ("call", "put"):
        errors = [abs(_gap(option, n)) for n in (100, 200, 400, 800)]
        assert errors[0] > errors[1] > errors[2] > errors[3]
        assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)
        assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.1)
        assert errors[2] / errors[3] == pytest.approx(4.0, rel=0.1)


def test_other_european_cases_stay_near_the_closed_form():
    for spot, strike, maturity, rate, volatility in OTHERS:
        for option in ("call", "put"):
            closed = black_scholes_price(spot, strike, maturity, rate, volatility, option).price
            coarse = finite_difference_price(
                spot, strike, maturity, rate, volatility, option, n_spot=200, n_time=200
            )
            fine = finite_difference_price(
                spot, strike, maturity, rate, volatility, option, n_spot=400, n_time=400
            )
            assert abs(coarse.price - closed) < 2e-2
            assert abs(fine.price - closed) < 5e-3
            assert abs(fine.price - closed) <= abs(coarse.price - closed) + 1e-12


def test_call_minus_put_stays_on_the_forward():
    call = finite_difference_price(**ATM, option="call", n_spot=200, n_time=200, spot_max=400.0)
    put = finite_difference_price(**ATM, option="put", n_spot=200, n_time=200, spot_max=400.0)
    parity = synthetic_forward(ATM["spot"], ATM["strike"], ATM["maturity"], ATM["rate"])
    assert call.price - put.price == pytest.approx(parity, abs=1e-6)


def test_zero_maturity_and_zero_volatility_use_the_closed_form():
    intrinsic = black_scholes_price(120.0, 100.0, 0.0, 0.05, 0.2, "put")
    at_expiry = finite_difference_price(120.0, 100.0, 0.0, 0.05, 0.2, "put", n_spot=20, n_time=5)
    assert at_expiry.scheme == "closed-form"
    assert at_expiry.price == pytest.approx(intrinsic.price, abs=1e-12)

    forward = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.0, "call")
    certain = finite_difference_price(100.0, 100.0, 1.0, 0.05, 0.0, "call")
    assert certain.scheme == "closed-form"
    assert certain.price == pytest.approx(forward.price, abs=1e-12)


def test_default_domain_on_the_standard_case_is_four_times_the_spot():
    finite = finite_difference_price(**ATM, option="call", n_spot=50, n_time=50)
    assert finite.spot_max == 400.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_spot=1),
        dict(n_time=0),
        dict(n_spot=True),
        dict(spot_max=100.0),
        dict(spot_max=50.0),
    ],
)
def test_rejects_a_bad_grid(kwargs):
    with pytest.raises(ValueError):
        finite_difference_price(**ATM, option="call", **kwargs)
