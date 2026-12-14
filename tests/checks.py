"""테스트에서 공통으로 사용하는 허용오차. 라이브러리 기능에는 포함되지 않는다."""

ABS_TOL = 1e-7
REL_TOL = 1e-7


def assert_close(actual: float, expected: float, label: str = "") -> None:
    """``|actual - expected| <= 1e-7 + 1e-7 * |expected|``."""

    tolerance = ABS_TOL + REL_TOL * abs(expected)
    gap = abs(actual - expected)
    if gap > tolerance:
        prefix = f"{label}: " if label else ""
        raise AssertionError(
            f"{prefix}{actual!r} vs {expected!r}, gap {gap:.3e} > tolerance {tolerance:.3e}"
        )