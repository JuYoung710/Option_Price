"""
NDXP 내재변동성 분석 재현 스크립트
=================================

목적
----
이미 만들어 둔 결과 파일 ndxp_20261203_iv.csv (120개 계약, 보정 60 / 검증 60)를
원자료(nasdaq_ndx_dec18.json)에서 다시 계산해 재현한다.
결과는 새 파일 ndxp_20261203_iv_reproduced.csv 에만 쓰고, 기존 CSV와 PNG는 건드리지 않는다.

데이터에 대한 주의 (면접 대비)
-----------------------------
* 대체 데이터: KOSPI200 옵션 체결가/호가는 KRX 로그인 문제로 받지 못해서,
  나스닥이 공개한 나스닥100 주간옵션 NDXP 호가를 대신 썼다.
  NDXP는 유럽형(만기에만 행사)이라 블랙-숄즈/블랙 공식의 가정과 맞고,
  오후(PM) 결제 주간옵션이다. 따라서 이 결과는 KOSPI200 결과로 말하면 안 된다.
* NDX가 아니라 NDXP를 쓴 이유: 같은 만기에 월물 NDX(오전 결제, 유럽형)와
  주간 NDXP(오후 결제)가 함께 있다. NDXP 쪽 호가 스프레드가 더 좁고,
  풋-콜 패리티로 구한 등가격 근처 내재 선도가격의 흩어짐(범위)이
  NDXP 약 3.94, NDX 약 10.28로 NDXP가 훨씬 안정적이었다. 스크립트가 이 값을 다시 계산해 출력한다.
* 금리: 2026-12-02 미국 1개월 국채수익률(FRED DGS1MO) 4.29%를
  상수 연속복리 금리로 둔 '대용값'이다. 금리커브를 부트스트래핑한 것이 아니다.
* 평가일 2026-12-03, 지수 27,610.99, 만기 2026-12-18, 잔존만기 T = 15/365 (Actual/365).

절차
----
1. NDXP 행만 쓰고, 콜·풋 모두 매수/매도 호가가 있고 bid > 0, ask >= bid 인 행사가만 남긴다.
   가격은 중간호가 (bid + ask) / 2. 거래량 필터는 없다.
2. 행사가 오름차순으로 정렬한 뒤 하나씩 번갈아 보정(짝수 인덱스) / 검증(홀수 인덱스)으로 나눈다.
   (분할은 머니니스 창을 자르기 '전', 유효한 전체 행사가 목록에서 적용한다.)
3. 보정용 행사가 중 |K/S - 1| <= 1.5% 인 것에서 F_i = K + (C_mid - P_mid) / DF,
   그 중앙값을 선도가격 F로 쓴다 (풋-콜 패리티: C - P = DF * (F - K)).
4. |ln(K/F)| <= 0.06 창 안의 행사가만 쓰고, K >= F 이면 외가격 콜, K < F 이면 외가격 풋을 쓴다.
5. 블랙(선도) 공식으로 가격을 계산하고, 외가격 중간호가에 맞는 내재변동성을 이분법으로 구한다.
6. 단일 변동성 sigma는 보정용 계약에서 (모형가 - 중간호가)^2 의 합을 최소화해서 정한다.
7. inside_bid_ask = 모형가가 매수호가와 매도호가 사이에 있는지 (bid <= model <= ask).

실행
----
  cd /workspace/fin-eng-project/market-data
  ./.venv_analysis/bin/python ndxp_analysis.py
"""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
RAW_JSON = HERE / "nasdaq_ndx_dec18.json"
TARGET_CSV = HERE / "ndxp_20261203_iv.csv"          # 비교 대상 (읽기만 함)
OUT_CSV = HERE / "ndxp_20261203_iv_reproduced.csv"  # 새로 쓰는 파일

S = 27_610.99          # 지수 (LATEST INDEX VALUE, 2026-12-03)
T = 15 / 365           # 2026-12-03 ~ 2026-12-18, Actual/365
R = 0.0429             # 미국 1개월 국채 4.29% (상수 연속복리 대용)
DF = math.exp(-R * T)  # 할인계수
FWD_BAND = 0.015       # 선도가격 추정에 쓸 행사가 범위 |K/S - 1| <= 1.5%
WINDOW = 0.06          # 분석 창 |ln(K/F)| <= 0.06


# ---------------------------------------------------------------- 데이터 읽기
def _num(x):
    """'27,610.99' -> 27610.99, '--' 나 빈 값 -> None"""
    if x in (None, "", "--"):
        return None
    return float(str(x).replace(",", ""))


def _root(row):
    """drillDownURL 에서 옵션 루트(ndx / ndxp)를 읽는다."""
    m = re.search(r"call-put-options/([a-z]+)", row.get("drillDownURL") or "")
    return m.group(1) if m else None


def load_valid_quotes(root):
    """해당 루트에서 콜·풋 호가가 모두 정상인 행사가만 골라 오름차순으로 돌려준다."""
    rows = json.loads(RAW_JSON.read_text())["data"]["table"]["rows"]
    out = []
    for row in rows:
        if _root(row) != root:
            continue
        K = _num(row["strike"])
        cb, ca, pb, pa = (_num(row[k]) for k in ("c_Bid", "c_Ask", "p_Bid", "p_Ask"))
        if None in (K, cb, ca, pb, pa):
            continue
        if cb > 0 and pb > 0 and ca >= cb and pa >= pb:
            out.append(dict(K=K, cb=cb, ca=ca, pb=pb, pa=pa,
                            cm=(cb + ca) / 2, pm=(pb + pa) / 2))
    out.sort(key=lambda o: o["K"])
    return out


# ---------------------------------------------------------------- 가격 공식
def black_price(F, K, sigma, df, T, is_call):
    """블랙(선도) 공식. 할인된 선도가격을 기초자산으로 본다."""
    if sigma <= 0:
        intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
        return df * intrinsic
    sq = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / sq
    d2 = d1 - sq
    if is_call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def implied_vol_bisection(price, F, K, df, T, is_call, lo=1e-6, hi=5.0, tol=1e-12):
    """이분법 내재변동성. 블랙 가격은 sigma에 대해 단조증가하므로 구간을 반씩 줄인다."""
    f = lambda s: black_price(F, K, s, df, T, is_call) - price
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")  # 무차익 범위를 벗어난 가격
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- 선도가격
def implied_forwards(quotes):
    """|K/S - 1| <= 1.5% 인 행사가마다 F_i = K + (C - P)/DF."""
    return np.array([o["K"] + (o["cm"] - o["pm"]) / DF
                     for o in quotes if abs(o["K"] / S - 1) <= FWD_BAND])


def root_comparison():
    """NDXP vs NDX: 등가격 근처 내재 선도가격의 흩어짐과 스프레드 비교."""
    info = {}
    for root in ("ndxp", "ndx"):
        q = load_valid_quotes(root)
        Fs = implied_forwards(q)
        near = [o for o in q if abs(o["K"] / S - 1) <= FWD_BAND]
        spreads = [(o["ca"] - o["cb"]) + (o["pa"] - o["pb"]) for o in near]
        info[root] = dict(n_valid=len(q), n_near=len(Fs), F_median=float(np.median(Fs)),
                          F_range=float(Fs.max() - Fs.min()),
                          F_std=float(Fs.std(ddof=1)),
                          mean_spread=float(np.mean(spreads)))
    return info


# ---------------------------------------------------------------- 본 분석
def main():
    quotes = load_valid_quotes("ndxp")

    # 2. 분할: 전체 유효 행사가를 오름차순으로 두고 짝수 인덱스 = 보정, 홀수 = 검증
    for i, o in enumerate(quotes):
        o["set"] = "보정" if i % 2 == 0 else "검증"

    # 3. 선도가격: 보정용 행사가 중 등가격 근처의 패리티 선도 중앙값
    calib_all = [o for o in quotes if o["set"] == "보정"]
    Fs = implied_forwards(calib_all)
    F = float(np.median(Fs))

    # 4. 창 + 외가격 선택
    records = []
    for o in quotes:
        k = math.log(o["K"] / F)
        if abs(k) > WINDOW:
            continue
        is_call = o["K"] >= F
        if is_call:
            side, mid, bid, ask = "콜", o["cm"], o["cb"], o["ca"]
        else:
            side, mid, bid, ask = "풋", o["pm"], o["pb"], o["pa"]
        records.append(dict(set=o["set"], strike=o["K"], side=side, is_call=is_call,
                            market_mid=mid, bid=bid, ask=ask, spread=ask - bid,
                            log_moneyness=k))

    # 5. 이분법 내재변동성
    for rec in records:
        rec["implied_vol"] = implied_vol_bisection(
            rec["market_mid"], F, rec["strike"], DF, T, rec["is_call"])

    # 6. 단일 변동성: 보정용 계약의 가격 오차 제곱합 최소화
    calib = [rec for rec in records if rec["set"] == "보정"]

    def sse(sigma):
        return sum((black_price(F, rec["strike"], sigma, DF, T, rec["is_call"])
                    - rec["market_mid"]) ** 2 for rec in calib)

    opt = minimize_scalar(sse, bounds=(0.01, 2.0), method="bounded",
                          options={"xatol": 1e-14})
    sigma = float(opt.x)

    # 7. 모형가격과 호가 안 여부
    for rec in records:
        m = black_price(F, rec["strike"], sigma, DF, T, rec["is_call"])
        rec["model_constant_vol"] = m
        rec["model_minus_market"] = m - rec["market_mid"]
        rec["inside_bid_ask"] = "yes" if rec["bid"] <= m <= rec["ask"] else "no"

    # 새 CSV 저장 (기존 파일과 같은 열 순서, 소수 4자리)
    cols = ["set", "strike", "side", "market_mid", "bid", "ask", "spread",
            "model_constant_vol", "model_minus_market", "implied_vol",
            "log_moneyness", "inside_bid_ask"]
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for rec in records:
            w.writerow([rec["set"], f"{rec['strike']:.0f}", rec["side"]]
                       + [f"{rec[c]:.4f}" for c in ("market_mid", "bid", "ask", "spread")]
                       + [f"{rec['model_constant_vol']:.4f}", f"{rec['model_minus_market']:.4f}",
                          f"{rec['implied_vol']:.6f}", f"{rec['log_moneyness']:.6f}",
                          rec["inside_bid_ask"]])

    # 요약 출력
    print("=== NDXP 내재변동성 분석 재현 ===")
    print(f"유효 NDXP 행사가 수: {len(quotes)},  할인계수 DF = {DF:.8f}")
    print(f"선도가격 F = {F:.12f}  (보정용 {len(Fs)}쌍, 범위 {Fs.min():.3f} ~ {Fs.max():.3f})")
    print(f"단일 변동성 sigma = {sigma:.16f} ({sigma:.2%})")
    for name in ("보정", "검증"):
        grp = [rec for rec in records if rec["set"] == name]
        mae = np.mean([abs(rec["model_minus_market"]) for rec in grp])
        inside = sum(rec["inside_bid_ask"] == "yes" for rec in grp)
        print(f"{name}: n={len(grp)}, MAE={mae:.2f}, 호가 안 {inside}/{len(grp)}")
    for K in (records[0]["strike"], 27650.0, records[-1]["strike"]):
        rec = next(x for x in records if x["strike"] == K)
        print(f"K={K:.0f} {rec['side']} ({rec['set']}): mid={rec['market_mid']:.2f}, "
              f"IV={rec['implied_vol']:.4%}, model={rec['model_constant_vol']:.2f}")

    comp = root_comparison()
    print("--- NDXP vs NDX (등가격 근처 |K/S-1|<=1.5%, 콜·풋 호가 정상인 행사가) ---")
    for root, c in comp.items():
        print(f"{root.upper()}: 근처 {c['n_near']}개, 내재선도 중앙값 {c['F_median']:.2f}, "
              f"범위 {c['F_range']:.2f}, 표준편차 {c['F_std']:.2f}, "
              f"평균 (콜+풋) 스프레드 {c['mean_spread']:.2f}")

    compare_with_target()


def compare_with_target():
    """재현 CSV와 기존 CSV를 행 단위로 비교한다."""
    if not TARGET_CSV.exists():
        return
    a = list(csv.DictReader(TARGET_CSV.open()))
    b = list(csv.DictReader(OUT_CSV.open()))
    print(f"--- 기존 CSV 대조: 기존 {len(a)}행, 재현 {len(b)}행 ---")
    if len(a) != len(b):
        print("행 수가 다릅니다.")
        return
    key_mismatch = [(x["strike"], x["set"], y["set"], x["side"], y["side"])
                    for x, y in zip(a, b)
                    if (x["strike"], x["set"], x["side"]) != (y["strike"], y["set"], y["side"])]
    print("행사가/구분/콜풋 불일치:", len(key_mismatch), key_mismatch[:5])
    flag_mismatch = sum(x["inside_bid_ask"] != y["inside_bid_ask"] for x, y in zip(a, b))
    print("inside_bid_ask 불일치:", flag_mismatch)
    for c in ["market_mid", "bid", "ask", "spread", "model_constant_vol",
              "model_minus_market", "implied_vol", "log_moneyness"]:
        d = max(abs(float(x[c]) - float(y[c])) for x, y in zip(a, b))
        print(f"  {c:20s} 최대 절대차 = {d:.2e}")


if __name__ == "__main__":
    main()
