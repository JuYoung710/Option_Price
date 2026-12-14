"""블랙-숄즈 가정에 따른 유럽형 옵션 가격 계산.

폐쇄해, 앤티세틱 변수법 몬테카를로, 크랭크-니콜슨을 제공하고 QuantLib과 비교한다.
배당은 없고 이자율과 변동성은 상수이며, 만기에만 행사할 수 있다."""

from option_pricer.black_scholes import (
    BlackScholesResult,
    price as black_scholes_price,
    synthetic_forward,
)
from option_pricer.fdm import FiniteDifferenceResult, price as finite_difference_price
from option_pricer.monte_carlo import MonteCarloResult, price as monte_carlo_price
from option_pricer.quantlib_ref import (
    QuantLibResult,
    engine_price as quantlib_engine_price,
    price as quantlib_price,
)

__version__ = "0.1.0"

__all__ = [
    "BlackScholesResult",
    "FiniteDifferenceResult",
    "MonteCarloResult",
    "QuantLibResult",
    "black_scholes_price",
    "finite_difference_price",
    "monte_carlo_price",
    "quantlib_engine_price",
    "quantlib_price",
    "synthetic_forward",
]