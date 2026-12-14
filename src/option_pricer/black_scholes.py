"""유럽형 콜·풋의 블랙-숄즈 가격과 그릭을 계산한다.

아래 수식은 다음 가정을 사용한다.
- 주가는 기하 브라운 운동을 따른다.
- 무위험이자율과 변동성은 상수다.
- 배당수익률은 0이다. 배당 입력은 받지 않는다.
- 옵션은 만기에만 행사할 수 있는 유럽형이다.

만기이거나 변동성이 0이면, 확정된 만기 페이오프를 할인해 가격을 구한다.
선도가격과 행사가격이 같으면 가격 그래프가 꺾여 미분이 정의되지 않는다.
이때 델타와 로는 양쪽 기울기의 중간값으로 정한다.
이는 선도가격을 같게 유지하면서 총분산을 0으로 줄일 때의 그릭 극한과도 같다."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

from option_pricer._market import Market, OptionType, parse_market, validate_option


@dataclass(frozen=True, slots=True)
class BlackScholesResult:
    """유럽형 옵션 하나의 가격과 그릭.
    
    ``vega``는 변동성의 절대값에 대한 미분이다.
    변동성이 0.20에서 0.21로 1%p 오를 때 가격 변화는 약 ``0.01 * vega``다.
    ``rho``도 이자율의 절대값에 대한 미분이다.
    감마와 베가는 콜과 풋에서 같다."""

    option: OptionType
    price: float
    delta: float
    gamma: float
    vega: float
    rho: float


def synthetic_forward(spot: float, strike: float, maturity: float, rate: float) -> float:
    """배당이 없을 때 콜 매수와 풋 매도를 합친 포지션의 가치.
    
    값은 ``S - K exp(-r T)``다. 풋-콜 패리티에 따라
    콜 가격에서 풋 가격을 빼면 이 값과 같아야 한다."""

    market = parse_market(spot, strike, maturity, rate, 0.0)
    return market.spot - market.strike * math.exp(-market.rate * market.maturity)


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option: str = "call",
) -> BlackScholesResult:
    """유럽형 콜·풋의 가격과 델타, 감마, 베가, 로를 반환한다."""

    market = parse_market(spot, strike, maturity, rate, volatility)
    kind = validate_option(option)
    # 계산 경로 결정
    # totla_vol = \(\sigma\sqrt{T}\) : 만기까지 누적되는 주가 불확실성의 크기
    # 만기가 남아있고 변동성도 양수라면 일반 블랙-숄즈 공식 사용
    # 만기이거나 변동성이 0이라면 별도의 계산(일반 공식에 넣으면 분모가 0이라서)
    total_vol = market.volatility * math.sqrt(market.maturity)
    if total_vol == 0.0:
        return _price_zero_variance(market, kind)
    return _price_positive_variance(market, kind, total_vol)


def _price_positive_variance(
    market: Market,
    option: OptionType,
    total_vol: float,
) -> BlackScholesResult:
    sqrt_t = math.sqrt(market.maturity)
    variance = market.volatility * market.volatility
    d1 = (
        math.log(market.spot / market.strike)
        + (market.rate + 0.5 * variance) * market.maturity
    ) / total_vol
    d2 = d1 - total_vol
    # 할인계수, 미래에 받는 돈을 현재 가치로 바꾸는 비율
    discount = math.exp(-market.rate * market.maturity)
    cdf_d1 = float(norm.cdf(d1))
    cdf_d2 = float(norm.cdf(d2))
    pdf_d1 = float(norm.pdf(d1))

    # 그릭(Greeks) 계산: 주가•변동성•이자율 등이 변할 떄 옵션 가격이 얼마나 달라지는 구하는 것
    gamma = pdf_d1 / (market.spot * total_vol)
    vega = market.spot * pdf_d1 * sqrt_t

    if option == "call":
        value = market.spot * cdf_d1 - market.strike * discount * cdf_d2
        delta = cdf_d1
        rho = market.strike * market.maturity * discount * cdf_d2
    else:
        # 정규분포 값을 구해서 가격 계산
        cdf_minus_d1 = float(norm.cdf(-d1)) # 누적확률
        cdf_minus_d2 = float(norm.cdf(-d2))
        # 콜옵션 가격 계산
        value = market.strike * discount * cdf_minus_d2 - market.spot * cdf_minus_d1
        delta = cdf_d1 - 1.0
        rho = -market.strike * market.maturity * discount * cdf_minus_d2

    return BlackScholesResult(
        option=option,
        price=value,
        delta=delta,
        gamma=gamma,
        vega=vega,
        rho=rho,
    )


def _price_zero_variance(market: Market, option: OptionType) -> BlackScholesResult:
    """확정된 페이오프의 할인 가치와, 그래프가 꺾이는 지점 밖에서의 기울기를 구한다."""

    # 할인계수, 미래에 받는 돈을 현재 가치로 바꾸는 비율
    discount = math.exp(-market.rate * market.maturity)
    forward = market.spot * math.exp(market.rate * market.maturity)
    call_price = discount * max(forward - market.strike, 0.0)
    put_price = discount * max(market.strike - forward, 0.0)

    if forward > market.strike:
        call_delta = 1.0
        call_rho = market.strike * market.maturity * discount
    elif forward < market.strike:
        call_delta = 0.0
        call_rho = 0.0
    else:
        call_delta = 0.5
        call_rho = 0.5 * market.strike * market.maturity * discount

    if option == "call":
        value = call_price
        delta = call_delta
        rho = call_rho
    else:
        value = put_price
        delta = call_delta - 1.0
        rho = call_rho - market.strike * market.maturity * discount

    return BlackScholesResult(
        option=option,
        price=value,
        delta=delta,
        gamma=0.0,
        vega=0.0,
        rho=rho,
    )

"""
delta: 주가 변화에 대한 민감도
gamma: 주가가 바뀔 때 델타가 변하는 정도
vega: 변동성 변화에 대한 민감도
rho: 이자율 변화에 대한 민감도
"""