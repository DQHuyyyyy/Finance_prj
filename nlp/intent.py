from __future__ import annotations
import re
import datetime as dt
from dateutil.relativedelta import relativedelta
from typing import Optional, Literal

Resolution = Literal["1D","1W","1M"]

def _detect_ticker(text: str):
    import re
    stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
    cands = re.findall(r"\b([A-Z]{2,5})\b", text)
    cands = [c for c in cands if c not in stop]
    return cands[-1] if cands else None
def _detect_resolution(text: str) -> Resolution:
    t = text.lower()
    if "1d" in t or "1 ngày" in t: return "1D"
    if "1w" in t or "tuần" in t:   return "1W"
    if "1m" in t or "tháng" in t:  return "1M"
    return "1D"

def _first_day_of_month(y: int, m: int) -> dt.date:
    return dt.date(y, m, 1)

def _parse_date(s: str) -> Optional[dt.date]:
    try:
        y,m,d = map(int, s.split("-")); return dt.date(y,m,d)
    except: return None

def _detect_date_range(text: str, today=None):
    import re, datetime as dt
    from dateutil.relativedelta import relativedelta
    today = today or dt.date.today()
    t = text.lower().strip()

    m = re.search(r"đầu\s*tháng\\s*(\\d{1,2})", t)
    if m:
        month = int(m.group(1))
        year = today.year
        start = dt.date(year, month, 1)
        return start, today

    # m = re.search(r"(\d+)\s*ngày\s*gần\s*nhất", t)
    # if m:
    #     k = int(m.group(1))
    #     return today - dt.timedelta(days=k), today

    # (giữ các nhánh “3 tháng gần nhất”, “từ YYYY-MM-DD đến …”, “từ đầu tháng …”, … như bạn đã có)
    return None, None
def _need_indicator(text: str):
    t = text.lower()
    m = re.search(r"(sma|simple moving average)\s*(\d+)?", t)
    if m: return "SMA", int(m.group(2)) if m.group(2) else 20
    m = re.search(r"(rsi)\s*(\d+)?", t)
    if m: return "RSI", int(m.group(2)) if m.group(2) else 14
    return None, None

def parse_intent(question: str) -> dict:
    ticker = _detect_ticker(question) or ""
    resolution = _detect_resolution(question)
    start, end = _detect_date_range(question)
    indicator, window = _need_indicator(question)
    lower = question.lower()
    intent = "company_info" if any(k in lower for k in ["thông tin","doanh nghiệp","công ty","profile","ngành","vốn hóa"]) else "price"
    return {"intent": intent, "ticker": ticker, "resolution": resolution,
            "start": start, "end": end, "indicator": indicator, "window": window}
