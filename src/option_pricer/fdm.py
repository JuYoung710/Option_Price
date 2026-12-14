"""크랭크-니콜슨 유한차분으로 유럽형 콜·풋의 가격을 구한다.

만기 페이오프에서 출발해 현재 방향으로 블랙-숄즈 방정식을 푼다.
남은 시간을 ``tau = T - t``로 놓고 배당이 없다고 하면 식은 다음과 같다.

    dV/dtau = 0.5 sigma^2 S^2 V_SS + r S V_S - r V.

주가 격자는 0부터 ``spot_max``까지 균일하며 시간 간격도 일정하다.
각 시간 단계는 명시적·암시적 오일러 방법을 절반씩 섞는다(theta = 1/2).
이것이 크랭크-니콜슨 방법이다. 경계 안쪽의 미지수는 삼중대각 연립방정식으로 구한다.
이자율과 변동성이 상수여서 계수 행렬은 시간 단계마다 동일하다.

경계에는 배당이 없을 때의 점근값을 사용한다.
콜은 S = 0에서 0, 먼 경계에서 S_max - K exp(-r tau)다.
풋은 S = 0에서 K exp(-r tau), 먼 경계에서 0이다.

페이오프가 행사가에서 꺾이므로 만기 감마는 그 지점에서 특이해진다.
시간 간격이 크면 행사가 근처에서 수치적인 진동이 생길 수 있다.
이때도 가격은 구할 수 있지만 정확도는 낮아진다.
해가 매끄러우면 주가·시간 간격을 모두 절반으로 줄일 때 오차는 약 1/4이 된다.
페이오프의 꺾임이 있으면 격자가 충분히 촘촘해져 주가 격자 오차가 주도할 때
이 수렴 비율에 가까워진다.

만기나 변동성이 0이면 격자를 풀지 않고 폐쇄해를 반환한다.
변동성이 0이면 확산항이 사라져 1차 방정식이 되므로,
여기서 쓰는 중심 차분 방식이 적합하지 않다."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np

from option_pricer._market import Market, OptionType, parse_market, validate_option
from option_pricer.black_scholes import price as black_scholes_price

_THETA = 0.5


@dataclass(frozen=True, slots=True)
class FiniteDifferenceResult:
    """주가·시간 격자로 계산한 유럽형 가격 또는 폐쇄해 결과.
    
    ``scheme``은 격자를 풀었으면 ``crank-nicolson``,
    만기나 변동성이 0이어서 폐쇄해를 썼으면 ``closed-form``이다.
    ``n_spot``은 주가 구간의 개수이며, 양쪽 경계를 포함한 격자점은 ``n_spot + 1``개다."""

    option: OptionType
    price: float
    n_spot: int
    n_time: int
    spot_max: float
    scheme: str


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option: str = "call",
    *,
    n_spot: int = 400,
    n_time: int = 400,
    spot_max: float | None = None,
) -> FiniteDifferenceResult:
    """주가·시간 격자에서 크랭크-니콜슨 방법으로 유럽형 콜·풋의 가격을 구한다.
    
    ``spot_max``의 기본값은 ``max(spot, strike)``의 4~8배다.
    현재 주가는 ``(0, spot_max)`` 안에 있어야 한다.
    먼 경계에 점근값을 적용할 수 있도록 ``spot_max``는 행사가격보다 커야 한다."""

    market = parse_market(spot, strike, maturity, rate, volatility)
    kind = validate_option(option)
    spot_steps = _as_index("n_spot", n_spot)
    time_steps = _as_index("n_time", n_time)
    if spot_steps < 2:
        raise ValueError("n_spot must be an integer of at least 2")
    if time_steps < 1:
        raise ValueError("n_time must be an integer of at least 1")
    upper = _resolve_spot_max(market, spot_max)

    if market.maturity == 0.0 or market.volatility == 0.0:
        closed = black_scholes_price(
            market.spot,
            market.strike,
            market.maturity,
            market.rate,
            market.volatility,
            kind,
        )
        return FiniteDifferenceResult(
            option=kind,
            price=closed.price,
            n_spot=spot_steps,
            n_time=time_steps,
            spot_max=upper,
            scheme="closed-form",
        )

    value = _crank_nicolson(market, kind, spot_steps, time_steps, upper)
    if not math.isfinite(value):
        raise ValueError("finite-difference price is not finite for these inputs")
    return FiniteDifferenceResult(
        option=kind,
        price=value,
        n_spot=spot_steps,
        n_time=time_steps,
        spot_max=upper,
        scheme="crank-nicolson",
    )


def _resolve_spot_max(market: Market, spot_max: float | None) -> float:
    if spot_max is None:
        upper = _default_spot_max(market)
    else:
        if isinstance(spot_max, bool):
            raise ValueError("spot_max must be a real number")
        try:
            upper = float(spot_max)
        except (TypeError, ValueError) as exc:
            raise ValueError("spot_max must be a real number") from exc
        if not math.isfinite(upper):
            raise ValueError("spot_max must be finite")
    if upper <= market.spot or upper <= market.strike:
        raise ValueError("spot_max must be greater than both spot and strike")
    return upper


def _default_spot_max(market: Market) -> float:
    scale = max(market.spot, market.strike)
    if market.maturity == 0.0 or market.volatility == 0.0:
        return 4.0 * scale
    log_span = (abs(market.rate) + 0.5 * market.volatility**2) * market.maturity
    log_span += 4.0 * market.volatility * math.sqrt(market.maturity)
    multiple = min(8.0, max(4.0, math.exp(log_span)))
    return multiple * scale


def _crank_nicolson(
    market: Market,
    option: OptionType,
    n_spot: int,
    n_time: int,
    spot_max: float,
) -> float:
    step = spot_max / n_spot
    dt = market.maturity / n_time
    spots = np.arange(1, n_spot, dtype=float) * step
    alpha = 0.5 * market.volatility**2 * spots**2 / step**2
    beta = market.rate * spots / (2.0 * step)
    lower_coeff = alpha - beta
    diag_coeff = -2.0 * alpha - market.rate
    upper_coeff = alpha + beta

    # 좌변 행렬 (I - theta dt L)을 만든다. 주대각선 바로 아래·위 대각선의 길이는 m-1이다.
    sub = -_THETA * dt * lower_coeff[1:]
    diag = 1.0 - _THETA * dt * diag_coeff
    sup = -_THETA * dt * upper_coeff[:-1]
    denominator, upper_factor = _factor(diag, sub, sup)

    if option == "call":
        values = np.maximum(spots - market.strike, 0.0)
    else:
        values = np.maximum(market.strike - spots, 0.0)

    for step_index in range(n_time):
        old_low, old_high = _boundaries(option, market, spot_max, step_index * dt)
        new_low, new_high = _boundaries(option, market, spot_max, (step_index + 1) * dt)
        left = np.empty_like(values)
        right = np.empty_like(values)
        left[0] = old_low
        left[1:] = values[:-1]
        right[-1] = old_high
        right[:-1] = values[1:]
        rhs = values + (1.0 - _THETA) * dt * (
            lower_coeff * left + diag_coeff * values + upper_coeff * right
        )
        rhs[0] += _THETA * dt * lower_coeff[0] * new_low
        rhs[-1] += _THETA * dt * upper_coeff[-1] * new_high
        values = _solve(denominator, upper_factor, sub, rhs)

    grid = np.concatenate(([0.0], spots, [spot_max]))
    low, high = _boundaries(option, market, spot_max, market.maturity)
    full = np.concatenate(([low], values, [high]))
    return float(np.interp(market.spot, grid, full))


def _boundaries(
    option: OptionType,
    market: Market,
    spot_max: float,
    tau: float,
) -> tuple[float, float]:
    discount = math.exp(-market.rate * tau)
    if option == "call":
        return 0.0, spot_max - market.strike * discount
    return market.strike * discount, 0.0


def _factor(diag: np.ndarray, sub: np.ndarray, sup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """변하지 않는 삼중대각 행렬에 대해 토머스 알고리즘의 전진 계산 계수를 구한다."""

    size = diag.size
    upper_factor = np.empty(max(size - 1, 0), dtype=float)
    denominator = np.empty(size, dtype=float)
    denominator[0] = diag[0]
    if size == 1:
        _require_pivot(denominator)
        return denominator, upper_factor
    upper_factor[0] = sup[0] / denominator[0]
    for index in range(1, size - 1):
        denominator[index] = diag[index] - sub[index - 1] * upper_factor[index - 1]
        upper_factor[index] = sup[index] / denominator[index]
    denominator[size - 1] = diag[size - 1] - sub[size - 2] * upper_factor[size - 2]
    _require_pivot(denominator)
    return denominator, upper_factor


def _solve(
    denominator: np.ndarray,
    upper_factor: np.ndarray,
    sub: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    size = rhs.size
    sweep = np.empty(size, dtype=float)
    sweep[0] = rhs[0] / denominator[0]
    for index in range(1, size):
        sweep[index] = (rhs[index] - sub[index - 1] * sweep[index - 1]) / denominator[index]
    solution = np.empty(size, dtype=float)
    solution[-1] = sweep[-1]
    for index in range(size - 2, -1, -1):
        solution[index] = sweep[index] - upper_factor[index] * solution[index + 1]
    return solution


def _require_pivot(denominator: np.ndarray) -> None:
    if not np.all(np.isfinite(denominator)) or np.any(np.abs(denominator) < 1e-14):
        raise ValueError("Crank-Nicolson linear system is singular for these inputs")


def _as_index(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
