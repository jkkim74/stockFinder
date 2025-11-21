import os, webbrowser
from datetime import datetime, timedelta
from pytz import timezone
import pandas as pd
import numpy as np
from pykrx import stock
from tqdm import tqdm

# ===== 설정 =====
MIN_VALUE_PREMIUM = 100_000_000_000     # 프리미엄: 거래대금 1000억
MIN_VALUE_NORMAL = 30_000_000_000       # 일반: 거래대금 300억
MIN_MCAP_PREMIUM = 500_000_000_000      # 프리미엄: 시가총액 5000억  
MIN_MCAP_NORMAL = 300_000_000_000       # 일반: 시가총액 3000억
WINDOW = 250
CACHE_FILE = "market_data_cache.csv"
EPS = 1e-6
TZ = timezone("Asia/Seoul")

# ===== 핵심 유틸리티 함수 =====
def safe_div(a, b, default=np.nan):
    """
    완전 안전한 나눗셈 함수
    - 0, NaN, 무한대 값 모두 처리
    - 극단적으로 큰 값도 필터링
    """
    try:
        if b is None or pd.isna(b) or abs(b) < EPS:
            return default
        result = a / b
        if not np.isfinite(result) or abs(result) > 1e10:
            return default
        return result
    except Exception:
        return default

def get_latest_valid_date():
    """
    강화된 거래일 탐색 함수
    - 30일 범위에서 검색
    - 주말 자동 스킵
    - 데이터 품질 검증 강화
    """
    today = datetime.now(TZ)
    
    for i in range(30):
        current_date = today - timedelta(days=i)
        
        # 주말 스킵
        if current_date.weekday() >= 5:
            continue
            
        d_str = current_date.strftime("%Y%m%d")
        try:
            df = stock.get_market_ohlcv_by_ticker(d_str, market="ALL")
            if df is not None and not df.empty:
                # 데이터 품질 검증
                total_value = df["거래대금"].replace(0, np.nan).sum()
                valid_closes = df["종가"].replace(0, np.nan).count()
                
                # 최소 1조 거래대금, 100개 종목 이상이어야 유효
                if total_value > 1_000_000_000_000 and valid_closes > 100:
                    print(f"[INFO] 유효 거래일 발견: {d_str} (거래대금: {total_value:,.0f}원, 종목수: {valid_closes}개)")
                    return d_str
        except Exception as e:
            print(f"[DEBUG] {d_str} 조회 실패: {e}")
            continue
    
    raise RuntimeError("30일 내 유효한 거래 데이터를 찾을 수 없습니다.")

def fetch_range(start, end):
    """데이터 수집 함수 - 주말 스킵 및 안전성 강화"""
    dr = pd.date_range(start=start, end=end)
    out = []
    
    for d in tqdm(dr, desc="일별 데이터 수집", ncols=90):
        # 주말 스킵
        if d.weekday() >= 5:
            continue
            
        s = d.strftime("%Y%m%d")
        try:
            data = stock.get_market_ohlcv_by_ticker(s, market="ALL")
            if data is None or data.empty:
                continue
                
            data = data.reset_index()
            data["날짜"] = s
            # 안전한 거래량 계산
            data["거래량"] = data.apply(
                lambda row: int(safe_div(row["거래대금"], row["종가"], 0)), axis=1
            )
            out.append(data)
        except Exception as e:
            print(f"[DEBUG] {s} 수집 실패: {e}")
            continue

    if not out:
        print("[WARN] 데이터 없음 - 최근 거래일로 대체")
        fallback = get_latest_valid_date()
        data = stock.get_market_ohlcv_by_ticker(fallback, market="ALL").reset_index()
        data["날짜"] = fallback
        data["거래량"] = data.apply(
            lambda row: int(safe_div(row["거래대금"], row["종가"], 0)), axis=1
        )
        out = [data]

    df = pd.concat(out, ignore_index=True)
    df.rename(columns={
        "티커": "Ticker", "시가": "OPEN", "고가": "HIGH", 
        "저가": "LOW", "종가": "CLOSE", "거래량": "VOL", "거래대금": "VALUE"
    }, inplace=True)
    return df

def ensure_cache(start_str, end_str):
    """캐시 관리 함수"""
    if os.path.exists(CACHE_FILE):
        df = pd.read_csv(CACHE_FILE, dtype={"날짜": str, "Ticker": str})
        have_max = pd.to_datetime(df["날짜"]).max()
        need_end = datetime.strptime(end_str, "%Y%m%d")
        
        if have_max < need_end:
            add_start = (have_max + timedelta(days=1)).strftime("%Y%m%d")
            add_data = fetch_range(add_start, end_str)
            if not add_data.empty:
                df = pd.concat([df, add_data], ignore_index=True)
                df.to_csv(CACHE_FILE, index=False, encoding="utf-8-sig")
    else:
        df = fetch_range(start_str, end_str)
        df.to_csv(CACHE_FILE, index=False, encoding="utf-8-sig")
    
    return df

# ===== 포맷팅 및 전략 함수 =====
def fmt_metric(val, metric):
    """지표별 HTML 포맷팅 - 안전성 강화"""
    if pd.isna(val) or not np.isfinite(val):
        return "N/A"
    
    val = float(val)
    v2 = round(val, 2)
    good = warn = False

    if metric == "PMI":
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

def classify_direction_and_reasons(pmi, vratio, pgap, closepos):
    """전략 분석 함수 - 안전성 검증 추가"""
    # 모든 값이 유한한지 확인
    if not all(np.isfinite([x for x in [pmi, vratio, pgap, closepos] if x is not None])):
        return "데이터 불충분", "관망", "지표 계산 오류"
    
    if pmi >= 1.5 or (pgap is not None and pgap > 8):
        return "단기 과열 → 조정 가능성", "1~3일", f"PMI={pmi:.2f}, Pgap={pgap:.1f}% (과열)"
    elif pmi >= 0.7 and closepos > 0.7 and vratio > 2:
        return "눌림 후 추가 상승 가능", "5~10일", f"PMI={pmi:.2f}, ClosePos={closepos:.2f}, 거래량={vratio:.2f}배"
    elif 0.3 <= pmi < 0.7:
        return "완만한 상승 지속", "7~15일", f"PMI={pmi:.2f} (상승초입)"
    elif closepos is not None and closepos < 0.4:
        return "단기 조정 가능", "3~5일", f"ClosePos={closepos:.2f} (하단마감)"
    else:
        return "횡보 또는 재정비 구간", "3~7일", f"PMI={pmi:.2f}"

def make_foreign_inst_comment(direction):
    """기관/외국인 시나리오 생성"""
    if "상승" in direction:
        return "[순매수 높음] 상승추세 강화 / [순매수 낮음] 상승둔화 가능"
    elif "과열" in direction:
        return "[순매수 높음] 단기 피크 / [순매수 낮음] 조정 확대"
    elif "조정" in direction:
        return "[순매수 높음] 낙폭 제한적 / [순매수 낮음] 약세 지속"
    else:
        return "[순매수 높음] 매집 중 / [순매수 낮음] 관망 국면"

def create_result_row(code, name, c_today, c_yday, rise_pct, PMI, Vratio, ClosePos, Pgap, newhigh):
    """결과 행 생성 - 모든 값 검증"""
    # 모든 지표값 안전성 검증
    safe_values = {}
    for key, val in [("PMI", PMI), ("Vratio", Vratio), ("ClosePos", ClosePos), ("Pgap", Pgap)]:
        safe_values[key] = val if np.isfinite(val) else np.nan
    
    return {
        "종목명": name,
        "상승률(%)": round(rise_pct, 2) if np.isfinite(rise_pct) else "N/A",
        "PMI_raw": safe_values["PMI"],
        "PMI": fmt_metric(safe_values["PMI"], "PMI"),
        "Vratio": fmt_metric(safe_values["Vratio"], "Vratio"),
        "ClosePos": fmt_metric(safe_values["ClosePos"], "ClosePos"),
        "Pgap(%)": fmt_metric(safe_values["Pgap"], "Pgap"),
        "신고가": newhigh
    }

# ===== 메인 함수 =====
def generate_html_report():
    """메인 리포트 생성 함수"""
    end_str = get_latest_valid_date()
    start_str = (datetime.strptime(end_str, "%Y%m%d") - timedelta(days=WINDOW + 30)).strftime("%Y%m%d")
    print(f"\n[INFO] 데이터 기준일: {end_str}")

    # 데이터 수집 및 전처리
    df = ensure_cache(start_str, end_str)
    print(f"[INFO] 원시 데이터: {len(df)}행")

    # 숫자형 변환
    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "VALUE", "VOL"]:
        df[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce")
    df["날짜"] = pd.to_datetime(df["날짜"], errors="coerce")

    # 피벗 테이블 생성
    close = df.pivot(index="날짜", columns="Ticker", values="CLOSE").ffill()
    openp = df.pivot(index="날짜", columns="Ticker", values="OPEN").ffill()
    high = df.pivot(index="날짜", columns="Ticker", values="HIGH").ffill()
    low = df.pivot(index="날짜", columns="Ticker", values="LOW").ffill()
    vol = df.pivot(index="날짜", columns="Ticker", values="VOL").ffill()
    value = df.pivot(index="날짜", columns="Ticker", values="VALUE").ffill()

    # 티커 포맷 통일
    for data_frame in [close, openp, high, low, vol, value]:
        data_frame.columns = data_frame.columns.astype(str).str.zfill(6)

    # 최신 데이터 추출
    today = close.iloc[-1]
    o_today, h_today, l_today = openp.iloc[-1], high.iloc[-1], low.iloc[-1]
    v_today, vol_today = value.iloc[-1], vol.iloc[-1]

    # 시가총액 데이터
    try:
        mcap_df = stock.get_market_cap_by_ticker(end_str, market="ALL")
        mcap_df.index = mcap_df.index.astype(str).str.replace("A", "").str.zfill(6)
    except Exception as e:
        print(f"[ERROR] 시가총액 데이터 조회 실패: {e}")
        return

    # 결과 저장 리스트
    results_premium, results_normal, strat_rows = [], [], []
    matched_premium, matched_normal = 0, 0

    # === 핵심 종목 분석 루프 ===
    for code in today.index:
        try:
            c_today = today[code]
            if pd.isna(c_today) or c_today <= EPS:
                continue

            # 안전한 전일 종가 탐색 (최대 10일 이내)
            recent_closes = close[code].replace(0, np.nan).ffill().iloc[-11:-1].dropna()
            if recent_closes.empty:
                continue
            c_yday = recent_closes.iloc[-1]

            # *** 핵심 안전장치: 전일 종가 검증 ***
            if pd.isna(c_yday) or c_yday <= EPS:
                print(f"[DEBUG] {code} 전일 종가 이상: {c_yday}")
                continue

            # 안전한 상승률 계산
            rise_pct = safe_div(c_today, c_yday, 1) - 1
            rise_pct *= 100
            
            if not np.isfinite(rise_pct) or rise_pct < 3:  # 최소 3% 상승
                continue

            # 시가총액 검증
            if code not in mcap_df.index:
                continue
            mcap = mcap_df.loc[code, "시가총액"]
            v1 = v_today[code]
            
            if pd.isna(mcap) or pd.isna(v1) or mcap <= 0 or v1 <= 0:
                continue

            # 기본 데이터 추출
            o, h, l = o_today[code], h_today[code], l_today[code]
            vol1 = vol_today[code]
            vol20_avg = vol.rolling(20, min_periods=5).mean().iloc[-1][code]

            # 핵심 지표 계산
            turnover = safe_div(v1, mcap)
            rise_ratio = safe_div(c_today, c_yday, 1) - 1
            PMI = turnover * rise_ratio * 100

            Vratio = safe_div(vol1, vol20_avg)
            Pgap = safe_div(o - c_yday, c_yday) * 100
            ClosePos = safe_div(c_today - l, h - l) if h > l else 0.5

            # 신고가 체크
            prev_high = close.rolling(250, min_periods=50).max().shift(1).iloc[-1].get(code, np.nan)
            newhigh = "✅" if not pd.isna(prev_high) and c_today >= prev_high - EPS else "–"

            name = stock.get_market_ticker_name(code)

            # 이중 필터링 시스템 적용
            # 프리미엄 조건 (기존 엄격한 기준)
            if (mcap >= MIN_MCAP_PREMIUM and v1 >= MIN_VALUE_PREMIUM and 
                rise_pct >= 5 and np.isfinite(PMI)):
                
                matched_premium += 1
                results_premium.append(create_result_row(
                    code, name, c_today, c_yday, rise_pct, PMI, Vratio, ClosePos, Pgap, newhigh
                ))
                
                # 전략 코멘트 (PMI 유효시만)
                if PMI >= 0.3:
                    direction, hold, reason = classify_direction_and_reasons(PMI, Vratio, Pgap, ClosePos)
                    strat_rows.append({
                        "종목명": name,
                        "현재가": f"{int(c_today):,}원",
                        "PMI": f"{PMI:.2f}",
                        "Vratio": f"{Vratio:.2f}" if np.isfinite(Vratio) else "N/A",
                        "향후 방향": direction,
                        "보유 일수": hold,
                        "판단 근거": reason,
                        "기관/외국인 시나리오": make_foreign_inst_comment(direction)
                    })

            # 일반 조건 (완화된 기준)
            elif (mcap >= MIN_MCAP_NORMAL and v1 >= MIN_VALUE_NORMAL and 
                  rise_pct >= 3 and np.isfinite(PMI)):
                
                matched_normal += 1
                results_normal.append(create_result_row(
                    code, name, c_today, c_yday, rise_pct, PMI, Vratio, ClosePos, Pgap, newhigh
                ))

        except Exception as e:
            print(f"[DEBUG] {code} 처리 오류: {e}")
            continue

    print(f"[INFO] 프리미엄 조건 통과: {matched_premium}개")
    print(f"[INFO] 일반 조건 통과: {matched_normal}개")

    # === HTML 리포트 생성 ===
    html_body = f"""
    <h3>📊 시장 요약</h3>
    <p><strong>프리미엄 조건</strong> (상승률 5%↑, 거래대금 1000억↑, 시총 5000억↑): <b>{matched_premium}개</b></p>
    <p><strong>일반 조건</strong> (상승률 3%↑, 거래대금 300억↑, 시총 3000억↑): <b>{matched_normal}개</b></p>
    """

    # 프리미엄 결과 테이블
    if results_premium:
        df_premium = pd.DataFrame(results_premium).sort_values("PMI_raw", ascending=False, na_position='last')
        df_premium = df_premium[["종목명", "상승률(%)", "PMI", "Vratio", "ClosePos", "Pgap(%)", "신고가"]]
        html_body += """
        <h3>🏆 프리미엄 종목 리스트</h3>
        <div class="premium-section">
        """ + df_premium.to_html(escape=False, index=False, classes="premium-table") + "</div>"

    # 일반 결과 테이블
    if results_normal:
        df_normal = pd.DataFrame(results_normal).sort_values("PMI_raw", ascending=False, na_position='last')
        df_normal = df_normal[["종목명", "상승률(%)", "PMI", "Vratio", "ClosePos", "Pgap(%)", "신고가"]]
        html_body += """
        <h3>📋 일반 종목 리스트</h3>
        <div class="normal-section">
        """ + df_normal.to_html(escape=False, index=False, classes="normal-table") + "</div>"

    # 전략 코멘트
    if strat_rows:
        df_strat = pd.DataFrame(strat_rows)
        html_body += "<h3>💡 전략 코멘트</h3>" + df_strat.to_html(escape=False, index=False)

    if not results_premium and not results_normal:
        html_body += "<h3>📋 조건에 맞는 종목이 없습니다.</h3>"

    # 설명 섹션
    desc = """
    <h3>📘 지수 해설 및 개선사항</h3>
    <ul>
      <li><b>PMI</b>: 거래대금/시가총액(회전율) × 수익률을 반영한 모멘텀 지수<br>
          <b>0.3~1.0</b>: 건강한 상승, <b>1.5 이상</b>: 단기 과열 신호</li>
      <li><b>Vratio</b>: 오늘 거래량 ÷ 20일 평균 거래량 (2배↑: 강세, 3배↑: 과열)</li>
      <li><b>ClosePos</b>: 종가 위치 (0.7↑: 강세, 0.4↓: 약세)</li>
      <li><b>Pgap</b>: 시가 갭 비율 (8%↑: 과열 신호)</li>
      <li><b>주요 개선사항</b>:
        <ul>
          <li>0으로 나누기 완전 방지 (inf 값 해결)</li>
          <li>거래일 탐색 범위 30일로 확대</li>
          <li>이중 필터링 시스템 (프리미엄/일반)</li>
          <li>데이터 품질 검증 강화</li>
        </ul>
      </li>
    </ul>
    """

    # 최종 HTML 생성
    html = f"""
    <html><head><meta charset='utf-8'>
    <title>PMI 리포트 {end_str} (개선판)</title>
    <style>
      body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f8f9fa; padding: 20px; line-height: 1.6; }}
      h1, h3 {{ color: #2c3e50; margin-top: 30px; }}
      h1 {{ border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
      table {{ border-collapse: collapse; width: 100%; margin: 15px 0; background: white; 
               box-shadow: 0 2px 8px rgba(0,0,0,0.1); border-radius: 8px; overflow: hidden; }}
      th {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; 
            padding: 12px 8px; font-weight: 600; text-align: center; }}
      td {{ padding: 10px 8px; text-align: center; border-bottom: 1px solid #eee; }}
      tr:hover {{ background-color: #f8f9fa; }}
      .premium-section {{ border-left: 4px solid #e74c3c; padding-left: 20px; margin: 20px 0; }}
      .normal-section {{ border-left: 4px solid #3498db; padding-left: 20px; margin: 20px 0; }}
      ul {{ margin-left: 20px; }}
      li {{ margin-bottom: 8px; }}
      .info-box {{ background: #e8f4fd; border: 1px solid #bee5eb; border-radius: 5px; 
                   padding: 15px; margin: 20px 0; }}
    </style></head><body>
      <h1>📈 Power Momentum Index (PMI) 종합 리포트 (완전 개선판)</h1>
      <div class="info-box">
        <p><b>📅 데이터 기준일:</b> {end_str}</p>
        <p><b>🔧 주요 개선:</b> inf 값 오류 해결, 이중 필터링, 안정성 강화</p>
      </div>
      {html_body}
      {desc}
    </body></html>
    """

    # 파일 저장 및 실행
    filename = f"PMI_report_{end_str}_improved.html"
    with open(filename, "w", encoding="utf-8-sig") as f:
        f.write(html)
    
    print(f"[INFO] 개선된 HTML 리포트 생성: {filename}")
    webbrowser.open(os.path.abspath(filename))

if __name__ == "__main__":
    generate_html_report()
