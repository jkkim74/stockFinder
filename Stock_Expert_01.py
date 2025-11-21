import os, webbrowser
from datetime import datetime, timedelta
from pytz import timezone
import pandas as pd
import numpy as np
from pykrx import stock
from tqdm import tqdm

# ===== 설정 =====
MIN_VALUE = 100_000_000_000     # 거래대금 1000억 (원)
MIN_MCAP  = 500_000_000_000     # 시가총액 5000억 (원)
WINDOW = 250
CACHE_FILE = "market_data_cache.csv"
EPS = 1e-6
TZ = timezone("Asia/Seoul")


# ===== 유틸 =====
def safe_div(a, b):
    try:
        if b in [0, None] or pd.isna(b) or b == 0:
            return np.nan
        return a / b
    except Exception:
        return np.nan


def get_latest_valid_date():
    """pykrx에서 실제 거래대금 데이터가 존재하는 최근 거래일 자동 탐색"""
    today = datetime.now(TZ)
    for i in range(10):
        d = (today - timedelta(days=i)).strftime("%Y%m%d")
        try:
            df = stock.get_market_ohlcv_by_ticker(d, market="ALL")
            if df is not None and not df.empty:
                if df["거래대금"].replace(0, np.nan).sum() > 0:
                    print(f"[INFO] 최근 실제 거래 데이터 발견: {d}")
                    return d
        except:
            continue
    raise RuntimeError("유효한 거래 데이터를 찾을 수 없습니다.")


def fetch_range(start, end):
    """start~end 기간 일별 전체 종목 OHLCV 수집"""
    dr = pd.date_range(start=start, end=end)
    out = []
    for d in tqdm(dr, desc="일별 데이터 수집", ncols=90):
        s = d.strftime("%Y%m%d")
        try:
            data = stock.get_market_ohlcv_by_ticker(s, market="ALL")
            if data.empty:
                continue
            data = data.reset_index()
            data["날짜"] = s
            # 거래량 역산
            data["거래량"] = (data["거래대금"] / data["종가"]).fillna(0).astype(int)
            out.append(data)
        except:
            continue

    if not out:
        print("[WARN] 데이터 없음 — 최근 거래일로 대체")
        fallback = get_latest_valid_date()
        data = stock.get_market_ohlcv_by_ticker(fallback, market="ALL").reset_index()
        data["날짜"] = fallback
        data["거래량"] = (data["거래대금"] / data["종가"]).fillna(0).astype(int)
        out = [data]

    df = pd.concat(out, ignore_index=True)
    df.rename(columns={
        "티커": "Ticker",
        "시가": "OPEN",
        "고가": "HIGH",
        "저가": "LOW",
        "종가": "CLOSE",
        "거래량": "VOL",
        "거래대금": "VALUE"
    }, inplace=True)
    return df


def ensure_cache(start_str, end_str):
    """CSV 캐시 활용 + 부족분만 추가 다운로드"""
    if os.path.exists(CACHE_FILE):
        df = pd.read_csv(CACHE_FILE, dtype={"날짜": str, "Ticker": str})
    else:
        df = fetch_range(start_str, end_str)
        df.to_csv(CACHE_FILE, index=False, encoding="utf-8-sig")
        return df

    have_max = pd.to_datetime(df["날짜"]).max()
    need_end = datetime.strptime(end_str, "%Y%m%d")
    if have_max < need_end:
        add = fetch_range((have_max + timedelta(days=1)).strftime("%Y%m%d"), end_str)
        if not add.empty:
            df = pd.concat([df, add], ignore_index=True)
            df.to_csv(CACHE_FILE, index=False, encoding="utf-8-sig")
    return df


# ===== 포맷 =====
def fmt_metric(val, metric):
    """지표별 HTML 표시 (PMI 스케일 조정 반영)"""
    if pd.isna(val):
        return ""
    val = float(val)
    v2 = round(val, 2)
    good = warn = False

    # *** 수정: PMI 스케일 조정 (보통 0~1.5 근처) ***
    if metric == "PMI":
        # 0.3~1.0 정도면 건강한 상승, 1.5 이상이면 과열 경계
        good = 0.3 <= val <= 1.0
        warn = val >= 1.5

    elif metric == "Vratio":
        good = 2 <= val <= 3
        warn = val > 3

    elif metric == "Pgap":
        good = 2 <= val <= 3
        warn = val > 8

    elif metric == "ClosePos":
        good = val >= 0.7
        warn = val < 0.4

    if good:
        return f"<b style='color:#ff0000; font-size:16px'>{v2} (좋음)</b>"
    if warn:
        return f"<b style='color:#0066ff; font-weight:bold'>{v2} (주의)</b>"
    return str(v2)


# ===== 전략 =====
def classify_direction_and_reasons(pmi, vratio, pgap, closepos):
    """
    PMI 스케일 변경에 맞춰 기준 재조정
    - 보통 PMI: 0.1~1.0
    - 1.5 이상이면 과열 가능성
    """
    if pmi >= 1.5 or pgap > 8:
        return "단기 과열 → 조정 가능성", "1~3일", f"PMI={pmi:.2f}, Pgap={pgap:.1f}% (과열)"

    elif pmi >= 0.7 and closepos > 0.7 and vratio > 2:
        return "눌림 후 추가 상승 가능", "5~10일", f"PMI={pmi:.2f}, ClosePos={closepos:.2f}, 거래량={vratio:.2f}배"

    elif 0.3 <= pmi < 0.7:
        return "완만한 상승 지속", "7~15일", f"PMI={pmi:.2f} (상승초입)"

    elif closepos < 0.4:
        return "단기 조정 가능", "3~5일", f"ClosePos={closepos:.2f} (하단마감)"

    else:
        return "횡보 또는 재정비 구간", "3~7일", f"PMI={pmi:.2f}, ClosePos={closepos:.2f}"


def make_foreign_inst_comment(direction):
    if "상승" in direction:
        return "[순매수 높음] 상승추세 강화 / [순매수 낮음] 상승둔화 가능"
    if "과열" in direction:
        return "[순매수 높음] 단기 피크 / [순매수 낮음] 조정 확대"
    if "조정" in direction:
        return "[순매수 높음] 낙폭 제한적 / [순매수 낮음] 약세 지속"
    return "[순매수 높음] 매집 중 / [순매수 낮음] 관망 국면"


# ===== 메인 =====
def generate_html_report():
    end_str = get_latest_valid_date()
    start_str = (datetime.strptime(end_str, "%Y%m%d") - timedelta(days=WINDOW + 30)).strftime("%Y%m%d")
    print(f"\n[INFO] 데이터 기준일: {end_str}")

    df = ensure_cache(start_str, end_str)
    print(f"[INFO] 원시 데이터 로우 수: {len(df)}")

    # 숫자형 변환
    for c in ["OPEN", "HIGH", "LOW", "CLOSE", "VALUE", "VOL"]:
        df[c] = pd.to_numeric(df.get(c, np.nan), errors="coerce")
    df["날짜"] = pd.to_datetime(df["날짜"], errors="coerce")

    # 피벗 테이블
    close = df.pivot(index="날짜", columns="Ticker", values="CLOSE").ffill()
    openp = df.pivot(index="날짜", columns="Ticker", values="OPEN").ffill()
    high = df.pivot(index="날짜", columns="Ticker", values="HIGH").ffill()
    low = df.pivot(index="날짜", columns="Ticker", values="LOW").ffill()
    vol = df.pivot(index="날짜", columns="Ticker", values="VOL").ffill()
    value = df.pivot(index="날짜", columns="Ticker", values="VALUE").ffill()

    # 티커 포맷統一
    close.columns = close.columns.astype(str).str.zfill(6)
    openp.columns = openp.columns.astype(str).str.zfill(6)
    high.columns = high.columns.astype(str).str.zfill(6)
    low.columns = low.columns.astype(str).str.zfill(6)
    vol.columns = vol.columns.astype(str).str.zfill(6)
    value.columns = value.columns.astype(str).str.zfill(6)

    # 오늘/전일 데이터
    today, yday = close.iloc[-1], close.iloc[-2]
    o_today, h_today, l_today = openp.iloc[-1], high.iloc[-1], low.iloc[-1]
    v_today = value.iloc[-1]
    vol_today = vol.iloc[-1]

    # 시가총액
    mcap_df = stock.get_market_cap_by_ticker(end_str, market="ALL")
    mcap_df.index = mcap_df.index.astype(str).str.replace("A", "").str.zfill(6)

    # *** 수정: 단위 보정 로직 제거 (모두 원단위로 일관 사용) ***
    print(f"[DEBUG] 평균 시가총액: {mcap_df['시가총액'].mean():.2f}")
    print(f"[DEBUG] 평균 거래대금(오늘): {v_today.mean():.2f}")
    print(f"[DEBUG] mcap_df 예시 인덱스: {mcap_df.index[:5].tolist()}")

    results, strat_rows = [], []
    matched = 0

    # === 종목 루프 ===
    for code in today.index:
        try:
            c_today = today[code]
            if pd.isna(c_today) or c_today == 0:
                continue

            # 최근 유효 종가로 전일 기준 구하기
            recent_valid = close[code].ffill().iloc[-6:-1].dropna()
            if recent_valid.empty:
                continue
            c_yday = recent_valid.iloc[-1]

            # 상승률(%)
            rise = (c_today / c_yday - 1) * 100
            if rise < 5:      # 당일 5% 이상 급등 종목만
                continue

            if code not in mcap_df.index:
                continue

            mcap = mcap_df.loc[code, "시가총액"]
            v1 = v_today[code]
            if mcap < MIN_MCAP or v1 < MIN_VALUE:
                continue

            matched += 1

            o = o_today[code]
            h = h_today[code]
            l = l_today[code]

            vol1 = vol_today[code]
            vol20v = vol.rolling(20).mean().iloc[-1][code]
            m5v = close.rolling(5).mean().iloc[-1][code]
            m20v = close.rolling(20).mean().iloc[-1][code]

            # 회전율 = 거래대금 / 시가총액
            turnover = safe_div(v1, mcap)

            # *** 핵심 수정: PMI 계산 공식 변경 ***
            # rise_ratio: 0.1 = 10% 상승
            rise_ratio = c_today / c_yday - 1
            PMI = turnover * rise_ratio * 100   # 보통 0.1~1.0 정도 스케일

            Vratio = safe_div(vol1, vol20v)
            Pgap = safe_div(o - c_yday, c_yday) * 100
            ClosePos = safe_div(c_today - l, h - l)

            prev_h = close.rolling(250, min_periods=250).max().shift(1).iloc[-1].get(code, np.nan)
            newhigh = "✅" if not pd.isna(prev_h) and c_today >= prev_h - EPS else "–"

            name = stock.get_market_ticker_name(code)

            results.append({
                "종목명": name,
                "상승률(%)": round(rise, 2),
                "PMI_raw": PMI,
                "PMI": fmt_metric(PMI, "PMI"),
                "Vratio": fmt_metric(Vratio, "Vratio"),
                "ClosePos": fmt_metric(ClosePos, "ClosePos"),
                "Pgap(%)": fmt_metric(Pgap, "Pgap"),
                "신고가": newhigh
            })

            # 전략 코멘트: PMI가 일정 이상일 때만
            if PMI >= 0.3:
                direction, hold, reason = classify_direction_and_reasons(PMI, Vratio, Pgap, ClosePos)
                strat_rows.append({
                    "종목명": name,
                    "현재가": f"{int(c_today):,}원",
                    "PMI": f"{PMI:.2f}",
                    "Vratio": f"{Vratio:.2f}",
                    "향후 방향": direction,
                    "보유 일수": hold,
                    "판단 근거": reason,
                    "기관/외국인 시나리오": make_foreign_inst_comment(direction)
                })
        except Exception:
            continue

    print(f"[INFO] 조건(5%↑,1000억↑,5000억↑) 통과 종목 수: {matched}")

    # === HTML 생성 ===
    if not results:
        html_body = "<h3>📋 조건에 맞는 종목이 없습니다.</h3>"
    else:
        df_list = pd.DataFrame(results).sort_values("PMI_raw", ascending=False)
        df_list = df_list[["종목명", "상승률(%)", "PMI", "Vratio", "ClosePos", "Pgap(%)", "신고가"]]
        html_body = (
            "<h3>📊 시장 요약</h3>"
            "<p>오늘의 상승 강세 종목 중 5% 이상 급등 및 PMI 지표 우수 종목을 집계했습니다.</p>"
        )
        html_body += "<h3>📋 종목 리스트 — PMI 순</h3>" + df_list.to_html(escape=False, index=False)

    if strat_rows:
        df_strat = pd.DataFrame(strat_rows).sort_values("PMI", ascending=False)
        html_body += "<h3>💡 전략 코멘트 — PMI 순</h3>" + df_strat.to_html(escape=False, index=False)

    # 설명 부분: PMI 정의도 수정
    desc = """
    <h3>📘 지수 해설 — 초보자도 이해하기 쉽게</h3>
    <ul>
      <li><b>PMI</b>: <u>거래대금/시가총액(회전율) × 수익률</u>을 반영한 모멘텀 지수입니다.<br>
          보통 <b>0.3~1.0</b>이면 건강한 상승, <b>1.5 이상이면 단기 과열</b> 신호로 볼 수 있습니다.</li>
      <li><b>Vratio</b>: 오늘 거래량 ÷ 20일 평균 거래량. 2배↑면 매수세 강, 3배↑면 과열.</li>
      <li><b>ClosePos</b>: 종가가 일중 어디서 마감됐는지. 0.7↑면 강세, 0.4↓면 약세.</li>
      <li><b>Pgap</b>: 시가가 전일 대비 얼마나 높은지. 8%↑면 갭 과열 신호.</li>
      <li><b>신고가</b>: 최근 1년 고가 갱신이면 ✅ 표시.</li>
    </ul>
    """

    html = f"""
    <html><head><meta charset='utf-8'>
    <title>PMI 리포트 {end_str}</title>
    <style>
      body{{font-family:Arial; background:#f9f9f9; padding:20px;}}
      table{{border-collapse:collapse; width:100%; font-size:14px;}}
      th,td{{border:1px solid #ccc; padding:6px 8px; text-align:center;}}
      th{{background:#eee;}}
    </style></head><body>
      <h1>📈 Power Momentum Index (PMI) 종합 리포트</h1>
      <p><b>데이터 기준일:</b> {end_str}</p>
      {html_body}
      {desc}
    </body></html>
    """

    file = f"PMI_report_{end_str}.html"
    with open(file, "w", encoding="utf-8-sig") as f:
        f.write(html)
    print(f"[INFO] HTML 리포트 생성 완료: {file}")
    webbrowser.open(os.path.abspath(file))


if __name__ == "__main__":
    generate_html_report()
