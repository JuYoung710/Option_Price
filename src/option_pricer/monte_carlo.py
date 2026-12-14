"""앤티세틱 변수법 몬테카를로로 유럽형 콜·풋의 가격을 추정한다.

배당이 없는 위험중립 기하 브라운 운동을 가정한다::

    dS = r S dt + sigma S dW

정확한 로그정규 만기 분포에서 주가를 바로 추출한다.
따라서 블랙-숄즈 가격의 불편추정량이며, 시간 간격을 나누면서 생기는
근사 오차는 없다. 남는 것은 유한한 표본 수에 따른 오차다.

앤티세틱 변수법은 ``Z``와 ``-Z``로 구한 두 할인 페이오프를 평균낸다.
콜·풋 페이오프는 각각 ``Z``에 대해 한 방향으로 움직이므로,
두 페이오프는 음의 상관관계를 가지며 짝 평균의 분산이 줄어든다.
한 짝의 두 경로는 독립이 아니므로 표준오차는 개별 경로가 아닌 짝 평균으로 계산한다.

신뢰구간은 정규 근사에 기반한다. 이 모형 안에서의 표본오차를 나타내며,
모형 자체가 현실과 달라서 생기는 오차를 나타내지는 않는다.
깊은 외가격 옵션은 표본 수가 적으면 페이오프가 전부 0일 수 있다.
그때는 실제 가격이 양수여도 신뢰구간이 0 한 점으로 줄어든다.
예제의 기본 입력은 등가격이어서 이 영향이 작다."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from option_pricer._market import parse_market, validate_option
from option_pricer.black_scholes import price as black_scholes_price


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """몬테카를로 가격, 표준오차, 정규 근사 신뢰구간.
    
    ``n_paths``는 추출한 만기 주가의 개수다.
    앤티세틱 변수법을 쓰면 ``n_pairs = n_paths / 2``이며,
    표준오차는 짝 평균의 표준편차를 ``sqrt(n_pairs)``로 나눈 값이다.
    사용하지 않으면 ``n_pairs``는 ``None``이고, ``sqrt(n_paths)``로 나눈다."""

    option: str
    price: float
    standard_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    n_pairs: int | None
    antithetic: bool
    confidence: float

    def contains(self, value: float) -> bool:
        return self.ci_low <= value <= self.ci_high


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option: str = "call",
    *,
    n_paths: int = 100_000,
    seed: int | None = None,
    antithetic: bool = True,
    confidence: float = 0.95,
) -> MonteCarloResult:
    """위험중립 시뮬레이션으로 유럽형 옵션 가격을 추정한다.
    
    ``n_paths``는 추출할 만기 주가의 개수다. 앤티세틱 변수법은 4 이상의 짝수가 필요하다.
    ``seed``를 고정하면 NumPy 난수 생성기가 같은 결과를 재현한다.
    ``None``이면 매번 새로운 시드로 시작한다."""

    market = parse_market(spot, strike, maturity, rate, volatility)
    kind = validate_option(option)
    path_count = _as_index("n_paths", n_paths)
    seed_value = _as_seed(seed)
    _validate_confidence(confidence)
    if not isinstance(antithetic, bool):
        raise ValueError("antithetic must be True or False")
    _validate_path_count(path_count, antithetic)

    if market.volatility == 0.0 or market.maturity == 0.0:
        closed = black_scholes_price(
            market.spot,
            market.strike,
            market.maturity,
            market.rate,
            market.volatility,
            kind,
        )
        return _pack(
            option=kind,
            value=closed.price,
            standard_error=0.0,
            n_paths=path_count,
            antithetic=antithetic,
            confidence=confidence,
        )

    rng = np.random.default_rng(seed_value)
    sqrt_t = math.sqrt(market.maturity)
    drift = (market.rate - 0.5 * market.volatility * market.volatility) * market.maturity
    diffusion = market.volatility * sqrt_t
    log_spot = math.log(market.spot)
    discount = math.exp(-market.rate * market.maturity)

    if antithetic:
        draws = rng.standard_normal(path_count // 2)
        spot_up = np.exp(log_spot + drift + diffusion * draws)
        spot_down = np.exp(log_spot + drift - diffusion * draws)
        samples = discount * 0.5 * (
            _payoff(spot_up, market.strike, kind) + _payoff(spot_down, market.strike, kind)
        )
    else:
        draws = rng.standard_normal(path_count)
        terminal = np.exp(log_spot + drift + diffusion * draws)
        samples = discount * _payoff(terminal, market.strike, kind)

    value = float(np.mean(samples))
    standard_error = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
    return _pack(
        option=kind,
        value=value,
        standard_error=standard_error,
        n_paths=path_count,
        antithetic=antithetic,
        confidence=confidence,
    )


def _payoff(terminal: np.ndarray, strike: float, option: str) -> np.ndarray:
    if option == "call":
        return np.maximum(terminal - strike, 0.0)
    return np.maximum(strike - terminal, 0.0)


def _pack(
    *,
    option: str,
    value: float,
    standard_error: float,
    n_paths: int,
    antithetic: bool,
    confidence: float,
) -> MonteCarloResult:
    z = float(norm.ppf(0.5 + confidence / 2.0))
    half_width = z * standard_error
    return MonteCarloResult(
        option=option,
        price=value,
        standard_error=standard_error,
        ci_low=value - half_width,
        ci_high=value + half_width,
        n_paths=n_paths,
        n_pairs=(n_paths // 2) if antithetic else None,
        antithetic=antithetic,
        confidence=confidence,
    )


def _validate_path_count(n_paths: int, antithetic: bool) -> None:
    if antithetic:
        if n_paths < 4 or n_paths % 2 != 0:
            raise ValueError(
                "antithetic Monte Carlo needs an even n_paths of at least 4"
            )
        return
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")


def _validate_confidence(confidence: float) -> None:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a probability strictly between 0 and 1")
    if not math.isfinite(float(confidence)) or not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be a probability strictly between 0 and 1")


def _as_index(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _as_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    return _as_index("seed", seed)