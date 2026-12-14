"""폐쇄해 검증: 패리티, 경계값, 알려진 가격, 유한차분으로 확인한 그릭."""

import math

import pytest

from option_pricer import black_scholes_price, synthetic_forward

# 교과서의 등가격 예제를 erf 함수로 별도 계산한 기준값
# S = K = 100, T = 1, r = 0.05, sigma = 0.2, q = 0.
ATM = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, volatility=0.2)
CALL_PRICE = 10.450583572185565
PUT_PRICE = 5.573526022256971
CALL_DELTA = 0.6368306511756191
PUT_DELTA = -0.3631693488243809
GAMMA = 0.0187620173458469
VEGA = 37.524034691693792
CALL_RHO = 53.232481545376345
PUT_RHO = -41.890460904695061


def test_textbook_atm_price_and_greeks():
    call = black_scholes_price(**ATM, option="call")
    put = black_scholes_price(**ATM, option="put")

    assert call.price == pytest.approx(CALL_PRICE, abs=1e-12)
    assert put.price == pytest.approx(PUT_PRICE, abs=1e-12)
    assert call.delta == pytest.approx(CALL_DELTA, abs=1e-12)
    assert put.delta == pytest.approx(PUT_DELTA, abs=1e-12)
    assert call.gamma == pytest.approx(GAMMA, abs=1e-12)
    assert put.gamma == pytest.approx(GAMMA, abs=1e-12)
    assert call.vega == pytest.approx(VEGA, abs=1e-12)
    assert put.vega == pytest.approx(VEGA, abs=1e-10)
    assert call.rho == pytest.approx(CALL_RHO, abs=1e-12)
    assert put.rho == pytest.approx(PUT_RHO, abs=1e-12)
    assert call.gamma == put.gamma
    assert call.vega == put.vega


def test_put_call_parity_on_a_grid():
    spots = (50.0, 80.0, 100.0, 150.0)
    strikes = (70.0, 100.0, 130.0)
    maturities = (0.25, 1.0, 2.5)
    rates = (-0.01, 0.0, 0.05, 0.12)
    volatilities = (0.05, 0.2, 0.8)

    for spot in spots:
        for strike in strikes:
            for maturity in maturities:
                for rate in rates:
                    for volatility in volatilities:
                        call = black_scholes_price(
                            spot, strike, maturity, rate, volatility, "call"
                        )
                        put = black_scholes_price(
                            spot, strike, maturity, rate, volatility, "put"
                        )
                        rhs = synthetic_forward(spot, strike, maturity, rate)
                        gap = call.price - put.price - rhs
                        assert abs(gap) <= 1e-8, (spot, strike, maturity, rate, volatility, gap)
                        assert call.delta - put.delta == pytest.approx(1.0, abs=1e-10)
                        rho_gap = strike * maturity * math.exp(-rate * maturity)
                        assert call.rho - put.rho == pytest.approx(rho_gap, abs=1e-8)
                        assert call.gamma == put.gamma
                        assert call.vega == put.vega


def test_expiry_is_intrinsic_and_payoff_slope():
    # 내가격·등가격·외가격을 확인한다. 만기(T = 0)에는 이자율이 가격에 영향을 주면 안 된다.
    cases = (
        (120.0, 100.0, "call", 20.0, 1.0),
        (120.0, 100.0, "put", 0.0, 0.0),
        (80.0, 100.0, "call", 0.0, 0.0),
        (80.0, 100.0, "put", 20.0, -1.0),
        (100.0, 100.0, "call", 0.0, 0.5),
        (100.0, 100.0, "put", 0.0, -0.5),
    )
    for spot, strike, option, value, delta in cases:
        result = black_scholes_price(spot, strike, 0.0, 0.07, 0.3, option)
        assert result.price == pytest.approx(value, abs=1e-12)
        assert result.delta == pytest.approx(delta, abs=1e-12)
        assert result.gamma == 0.0
        assert result.vega == 0.0
        assert result.rho == 0.0


def test_zero_volatility_is_the_discounted_forward_payoff():
    spot, maturity, rate = 100.0, 1.0, 0.05
    discount = math.exp(-rate * maturity)
    forward = spot * math.exp(rate * maturity)

    in_the_money = black_scholes_price(spot, 90.0, maturity, rate, 0.0, "call")
    out_of_the_money = black_scholes_price(spot, 110.0, maturity, rate, 0.0, "call")
    put_in_the_money = black_scholes_price(spot, 110.0, maturity, rate, 0.0, "put")
    put_out = black_scholes_price(spot, 90.0, maturity, rate, 0.0, "put")

    assert in_the_money.price == pytest.approx(discount * (forward - 90.0), abs=1e-12)
    assert in_the_money.delta == pytest.approx(1.0)
    assert out_of_the_money.price == pytest.approx(0.0, abs=1e-12)
    assert out_of_the_money.delta == pytest.approx(0.0)
    assert put_in_the_money.price == pytest.approx(discount * (110.0 - forward), abs=1e-12)
    assert put_in_the_money.delta == pytest.approx(-1.0)
    assert put_out.price == pytest.approx(0.0, abs=1e-12)
    assert put_out.delta == pytest.approx(0.0)
    assert put_out.rho == pytest.approx(0.0, abs=1e-12)

    kink_strike = spot * math.exp(rate * maturity)
    kink_call = black_scholes_price(spot, kink_strike, maturity, rate, 0.0, "call")
    kink_put = black_scholes_price(spot, kink_strike, maturity, rate, 0.0, "put")
    assert kink_call.price == pytest.approx(0.0, abs=1e-12)
    assert kink_put.price == pytest.approx(0.0, abs=1e-12)
    assert kink_call.delta == pytest.approx(0.5)
    assert kink_put.delta == pytest.approx(-0.5)
    assert kink_call.rho == pytest.approx(50.0, abs=1e-9)
    assert kink_put.rho == pytest.approx(-50.0, abs=1e-9)


def test_price_is_continuous_as_expiry_approaches_from_above():
    near = black_scholes_price(120.0, 100.0, 1e-8, 0.05, 0.2, "call")
    assert near.price == pytest.approx(20.0, abs=1e-4)
    assert near.delta == pytest.approx(1.0, abs=1e-3)


def test_no_arbitrage_bounds():
    call = black_scholes_price(**ATM, option="call")
    put = black_scholes_price(**ATM, option="put")
    lower_call = max(synthetic_forward(**{k: ATM[k] for k in ("spot", "strike", "maturity", "rate")}), 0.0)
    discount = math.exp(-ATM["rate"] * ATM["maturity"])
    assert lower_call - 1e-10 <= call.price <= ATM["spot"] + 1e-10
    assert max(ATM["strike"] * discount - ATM["spot"], 0.0) - 1e-10 <= put.price
    assert put.price <= ATM["strike"] * discount + 1e-10


def test_greeks_match_finite_differences():
    # 중앙 차분의 간격은 근사 오차가 그릭 값보다 충분히 작도록 정한다.
    # 동시에 가격 계산의 반올림 오차가 지배하지 않도록 너무 작게 잡지는 않는다.
    delta_step = 1e-4
    gamma_step = 0.25
    vol_step = 1e-4
    rate_step = 1e-5
    base = dict(strike=100.0, maturity=1.0, rate=0.05, volatility=0.2)

    for option in ("call", "put"):
        for spot in (80.0, 100.0, 120.0):
            mid = black_scholes_price(spot, option=option, **base)
            up = black_scholes_price(spot + delta_step, option=option, **base)
            down = black_scholes_price(spot - delta_step, option=option, **base)
            fd_delta = (up.price - down.price) / (2.0 * delta_step)
            assert mid.delta == pytest.approx(fd_delta, abs=1e-6)

            gamma_up = black_scholes_price(spot + gamma_step, option=option, **base)
            gamma_down = black_scholes_price(spot - gamma_step, option=option, **base)
            fd_gamma = (gamma_up.price - 2.0 * mid.price + gamma_down.price) / gamma_step**2
            assert mid.gamma == pytest.approx(fd_gamma, rel=2e-4, abs=1e-6)

            vol_up = black_scholes_price(
                spot, option=option, **{**base, "volatility": base["volatility"] + vol_step}
            )
            vol_down = black_scholes_price(
                spot, option=option, **{**base, "volatility": base["volatility"] - vol_step}
            )
            fd_vega = (vol_up.price - vol_down.price) / (2.0 * vol_step)
            assert mid.vega == pytest.approx(fd_vega, rel=1e-5, abs=1e-4)

            rate_up = black_scholes_price(
                spot, option=option, **{**base, "rate": base["rate"] + rate_step}
            )
            rate_down = black_scholes_price(
                spot, option=option, **{**base, "rate": base["rate"] - rate_step}
            )
            fd_rho = (rate_up.price - rate_down.price) / (2.0 * rate_step)
            assert mid.rho == pytest.approx(fd_rho, rel=1e-5, abs=1e-4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(spot=0.0, strike=100, maturity=1, rate=0.05, volatility=0.2), "spot"),
        (dict(spot=-1, strike=100, maturity=1, rate=0.05, volatility=0.2), "spot"),
        (dict(spot=100, strike=0, maturity=1, rate=0.05, volatility=0.2), "strike"),
        (dict(spot=100, strike=100, maturity=-0.1, rate=0.05, volatility=0.2), "maturity"),
        (dict(spot=100, strike=100, maturity=1, rate=0.05, volatility=-0.1), "volatility"),
        (dict(spot=float("nan"), strike=100, maturity=1, rate=0.05, volatility=0.2), "finite"),
        (dict(spot=100, strike=100, maturity=1, rate=float("inf"), volatility=0.2), "finite"),
    ],
)
def test_rejects_bad_market_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        black_scholes_price(**kwargs)


def test_rejects_unknown_option_type():
    with pytest.raises(ValueError, match="call"):
        black_scholes_price(100, 100, 1, 0.05, 0.2, "straddle")