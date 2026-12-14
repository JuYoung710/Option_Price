"""동일한 가정의 유럽형 옵션을 QuantLib으로 계산한다.

두 함수는 같은 가격 공식을 서로 다른 방식으로 사용한다.

- :func:`price`는 선도가격, 총표준편차 ``sigma * sqrt(T)``, 할인계수를
  ``BlackCalculator``에 전달한다. 만기는 폐쇄해와 같은 실수를 사용한다.
- :func:`engine_price`는 ``VanillaOption``을 만들고 ``AnalyticEuropeanEngine``으로 계산한다.
  Actual/365 Fixed는 실제 날짜 차이를 365로 나누므로, ``maturity * 365``는 정수여야 한다.
  평가일은 임의의 고정 날짜이며 수식에는 연 단위 기간만 들어간다.
  계산 후 QuantLib의 전역 평가일을 원래 값으로 복원한다.

배당은 없고 이자율과 변동성은 상수다.
베가는 변동성 절대값, 로는 이자율 절대값에 대한 미분으로 QuantLib과 단위가 같다.

총분산이 0이어도 가격은 폐쇄해와 같다. 다만 이 경계의 그릭은 별도 규칙을 따른다.
블랙-숄즈 모듈을 참고하고, QuantLib과 그릭을 비교할 때는 ``sigma * sqrt(T) > 0``으로 둔다."""

from __future__ import annotations

import math
from dataclasses import dataclass

from option_pricer._market import OptionType, parse_market, validate_option


@dataclass(frozen=True, slots=True)
class QuantLibResult:
    option: OptionType
    price: float
    delta: float
    gamma: float
    vega: float
    rho: float
    method: str


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option: str = "call",
) -> QuantLibResult:
    """QuantLib의 BlackCalculator로 유럽형 가격을 구한다. 만기는 연 단위 실수로 받는다."""

    market = parse_market(spot, strike, maturity, rate, volatility)
    kind = validate_option(option)
    ql = _quantlib()
    forward = market.spot * math.exp(market.rate * market.maturity)
    std_dev = market.volatility * math.sqrt(market.maturity)
    discount = math.exp(-market.rate * market.maturity)
    payoff = ql.PlainVanillaPayoff(_ql_type(ql, kind), market.strike)
    calculator = ql.BlackCalculator(payoff, forward, std_dev, discount)
    return QuantLibResult(
        option=kind,
        price=float(calculator.value()),
        delta=float(calculator.delta(market.spot)),
        gamma=float(calculator.gamma(market.spot)),
        vega=float(calculator.vega(market.maturity)),
        rho=float(calculator.rho(market.maturity)),
        method="black-calculator",
    )


def engine_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option: str = "call",
) -> QuantLibResult:
    """``AnalyticEuropeanEngine``으로 유럽형 가격을 구한다.
    
    엔진은 두 날짜 사이의 실제 일수를 365로 나누어 기간을 계산한다.
    따라서 ``maturity * 365``는 정수여야 한다."""

    market = parse_market(spot, strike, maturity, rate, volatility)
    kind = validate_option(option)
    day_count = market.maturity * 365.0
    n_days = int(round(day_count))
    if abs(n_days - day_count) > 1e-8:
        raise ValueError(
            "engine_price needs a maturity that is a whole number of "
            "Actual/365 Fixed days; use quantlib_price for any real maturity"
        )

    ql = _quantlib()
    today = ql.Date(2, 1, 2025)
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    settings.evaluationDate = today
    try:
        day_counter = ql.Actual365Fixed()
        dividend = ql.FlatForward(today, 0.0, day_counter)
        risk_free = ql.FlatForward(today, market.rate, day_counter)
        volatility_curve = ql.BlackConstantVol(
            today, ql.NullCalendar(), market.volatility, day_counter
        )
        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(market.spot)),
            ql.YieldTermStructureHandle(dividend),
            ql.YieldTermStructureHandle(risk_free),
            ql.BlackVolTermStructureHandle(volatility_curve),
        )
        exercise = ql.EuropeanExercise(today + n_days)
        payoff = ql.PlainVanillaPayoff(_ql_type(ql, kind), market.strike)
        vanilla = ql.VanillaOption(payoff, exercise)
        vanilla.setPricingEngine(ql.AnalyticEuropeanEngine(process))
        return QuantLibResult(
            option=kind,
            price=float(vanilla.NPV()),
            delta=float(vanilla.delta()),
            gamma=float(vanilla.gamma()),
            vega=float(vanilla.vega()),
            rho=float(vanilla.rho()),
            method="analytic-engine",
        )
    finally:
        settings.evaluationDate = previous


def _quantlib():
    try:
        import QuantLib as ql
    except ImportError as exc:
        raise ImportError(
            "QuantLib is required. Install it with: pip install QuantLib"
        ) from exc
    return ql


def _ql_type(ql, option: OptionType):
    if option == "call":
        return ql.Option.Call
    return ql.Option.Put