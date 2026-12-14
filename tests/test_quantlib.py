"""배당이 없고 이자율·변동성이 일정한 같은 조건에서 폐쇄해를 QuantLib과 비교한다."""

import pytest

from option_pricer import (
    black_scholes_price,
    quantlib_engine_price,
    quantlib_price,
)
from tests.checks import assert_close

# 총분산이 양수인 경우를 비교한다. 분산이 정확히 0일 때의 그릭은 별도 규칙이므로
# QuantLib 대신 페이오프의 기울기를 기준으로 검증한다.
POSITIVE = (
    (100.0, 100.0, 1.0, 0.05, 0.2),
    (100.0, 120.0, 0.75, 0.01, 0.35),
    (80.0, 100.0, 2.0, 0.08, 0.15),
    (50.0, 40.0, 0.25, -0.005, 0.5),
    (130.0, 90.0, 0.1, 0.0, 0.12),
)

ZERO_VARIANCE = (
    (120.0, 100.0, 0.0, 0.05, 0.2),
    (80.0, 100.0, 0.0, 0.05, 0.2),
    (100.0, 100.0, 0.0, 0.03, 0.2),
    (100.0, 100.0, 1.0, 0.05, 0.0),
    (100.0, 110.0, 1.0, 0.05, 0.0),
    (100.0, 90.0, 1.0, 0.05, 0.0),
)


def _assert_result(closed, reference, greeks: bool) -> None:
    assert_close(closed.price, reference.price, f"{closed.option} price")
    if not greeks:
        return
    assert_close(closed.delta, reference.delta, f"{closed.option} delta")
    assert_close(closed.gamma, reference.gamma, f"{closed.option} gamma")
    assert_close(closed.vega, reference.vega, f"{closed.option} vega")
    assert_close(closed.rho, reference.rho, f"{closed.option} rho")


@pytest.mark.parametrize("spot, strike, maturity, rate, volatility", POSITIVE)
@pytest.mark.parametrize("option", ["call", "put"])
def test_black_scholes_matches_quantlib_calculator(spot, strike, maturity, rate, volatility, option):
    closed = black_scholes_price(spot, strike, maturity, rate, volatility, option)
    reference = quantlib_price(spot, strike, maturity, rate, volatility, option)
    assert reference.method == "black-calculator"
    _assert_result(closed, reference, greeks=True)


@pytest.mark.parametrize("option", ["call", "put"])
def test_black_scholes_matches_the_analytic_engine(option):
    # 365/365와 180/365는 Actual/365 Fixed로 정확히 표현되는 연 단위 기간이다.
    for maturity in (1.0, 180.0 / 365.0):
        args = (100.0, 110.0, maturity, 0.04, 0.22, option)
        closed = black_scholes_price(*args)
        engine = quantlib_engine_price(*args)
        calculator = quantlib_price(*args)
        assert engine.method == "analytic-engine"
        _assert_result(closed, engine, greeks=True)
        _assert_result(closed, calculator, greeks=True)


@pytest.mark.parametrize("spot, strike, maturity, rate, volatility", ZERO_VARIANCE)
@pytest.mark.parametrize("option", ["call", "put"])
def test_zero_variance_price_matches_quantlib(spot, strike, maturity, rate, volatility, option):
    closed = black_scholes_price(spot, strike, maturity, rate, volatility, option)
    reference = quantlib_price(spot, strike, maturity, rate, volatility, option)
    _assert_result(closed, reference, greeks=False)


def test_engine_rejects_a_maturity_that_is_not_a_whole_day_count():
    with pytest.raises(ValueError, match="Actual/365"):
        quantlib_engine_price(100.0, 100.0, 0.5, 0.05, 0.2, "call")