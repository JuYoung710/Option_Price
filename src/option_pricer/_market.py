"""배당이 없는 유럽형 옵션의 공통 입력값을 검사한다."""
# 입력 검사

from __future__ import annotations

import math
from typing import Literal, NamedTuple

OptionType = Literal["call", "put"]


class Market(NamedTuple):
    """시장 입력값. ``maturity``는 연 단위이고, ``volatility``는 퍼센트가 아닌 소수다."""

    spot: float
    strike: float
    maturity: float
    rate: float
    volatility: float


def validate_option(option: str) -> OptionType:
    if option == "call" or option == "put":
        return option
    raise ValueError("option must be 'call' or 'put'")

# 값들을 검사하고 하나로 묶음
# 주가가 음수이거나 변동성이 음수이면 오류 발생, 이자율은 음수도 허용
def parse_market(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
) -> Market:
    raw = {
        "spot": spot,
        "strike": strike,
        "maturity": maturity,
        "rate": rate,
        "volatility": volatility,
    }
    values: dict[str, float] = {}
    for name, value in raw.items():
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a real number")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a real number") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        values[name] = number

    if values["spot"] <= 0.0:
        raise ValueError("spot must be positive")
    if values["strike"] <= 0.0:
        raise ValueError("strike must be positive")
    if values["maturity"] < 0.0:
        raise ValueError("maturity must be non-negative")
    if values["volatility"] < 0.0:
        raise ValueError("volatility must be non-negative")

    return Market(
        spot=values["spot"],
        strike=values["strike"],
        maturity=values["maturity"],
        rate=values["rate"],
        volatility=values["volatility"],
    )