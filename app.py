from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import datetime as dt
import re
from tools.vnstock_client import VnStockClient
from tools.indicators import sma, rsi
from nlp.intent import parse_intent
import numpy as np
from tools.tv_client import TvClient

app = FastAPI(title=" Finance Agent")

class AskPayload(BaseModel):
    question: str

def _fmt_vnd(x) -> str:
    try: return f"{int(round(float(x))):,}".replace(",", ".")
    except: return str(x)

def _default_range(resolution: str):
    today = dt.date.today()
    if resolution == "1D": return today - dt.timedelta(days=120), today
    if resolution == "1W": return today - dt.timedelta(days=365*2), today
    return today - dt.timedelta(days=365*5), today
def _extract_top_n(text: str, default: int = 10) -> int:
    """
    Bắt số N từ câu hỏi: 'top 5', 'top5', 'danh sách 3', '3 cổ đông', '3 ban lãnh đạo', ...
    Trả về trong [1, 50]; nếu không thấy thì trả default.
    """
    t = text.lower()

    import re
    pats = [
        r"\btop\s*(\d{1,2})\b",                              # top 5
        r"\btop(\d{1,2})\b",                                 # top5
        r"\b(?:danh\s*sách|list)\s*(\d{1,2})\b",             # danh sách 5
        r"\b(\d{1,2})\s*(?:cổ\s*đông|co\s*dong)\b",          # 5 cổ đông
        r"\b(\d{1,2})\s*(?:ban\s*lãnh\s*đạo|officer|hội\s*đồng)\b",  # 3 ban lãnh đạo
    ]
    for p in pats:
        m = re.search(p, t)
        if m:
            try:
                n = int(m.group(1))
                return max(1, min(50, n))
            except:
                pass
    return default

@app.get("/healthz")
def healthz(): return {"status": "ok"}

@app.post("/ask")

def ask(payload: AskPayload):
    q = payload.question.strip()
    parsed = parse_intent(q)
    client = VnStockClient()
    tv_client = TvClient()
    qlow = q.lower()
    # ===== Q10: Tính riêng SMA9 của mã X trong 2 tuần với timeframe 1D =====
    if ("sma9" in qlow or "sma 9" in qlow) and ("2 tuần" in qlow or "hai tuần" in qlow) and ("1d" in qlow or "1 d" in qlow or "1 ngày" in qlow):
        # 1) Lấy ticker
        ticker_q10 = parsed.get("ticker")
        if not ticker_q10:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM","SMA9","SMA"}
            cands = [t for t in m_tk if t not in stop]
            ticker_q10 = cands[0] if cands else None
        if not ticker_q10:
            return {"answer": "Vui lòng nêu rõ mã chứng khoán, ví dụ: 'VIC'."}

        # 2) Khoảng thời gian: 2 tuần gần đây (14 ngày lịch)
        today = dt.date.today()
        start_q10 = today - dt.timedelta(days=14)
        end_q10 = today

        df_q10 = client.fetch_trading_data(ticker_q10, start_q10, end_q10, "1D")
        if df_q10.empty:
            return {"answer": f"Không lấy được dữ liệu giá cho {ticker_q10} trong 2 tuần gần đây (khung 1D)."}

        # lọc chắc biên, sort theo ngày
        df_q10 = df_q10[(df_q10["date"] >= start_q10) & (df_q10["date"] <= end_q10)].copy()
        df_q10 = df_q10.sort_values("date").reset_index(drop=True)
        if df_q10.empty:
            return {"answer": f"Không có phiên giao dịch nào của {ticker_q10} trong 2 tuần gần đây."}

        # 3) Tính SMA9 trên giá đóng cửa
        df_q10["SMA9"] = sma(df_q10["close"], 9)

        # nếu có quá nhiều phiên, chỉ lấy tối đa 10 phiên gần nhất để in (giống sample)
        view = df_q10[["date","open","high","low","close","volume","SMA9"]].copy()
        view = view.tail(10)

        # chuẩn ngày để in header
        start_print = str(view["date"].min())
        end_print   = str(view["date"].max())

        # 4) Format để in đẹp (VND & volume, SMA9 vẫn là số, NaN giữ nguyên dạng text "NaN")
        view["date"] = view["date"].astype(str)
        for col in ["open","high","low","close"]:
            view[col] = view[col].map(_fmt_vnd)
        view["volume"] = view["volume"].map(lambda x: f"{int(x):,}".replace(",", "."))

        def fmt_sma(v):
            if pd.isna(v):
                return "NaN"
            try:
                return _fmt_vnd(v)
            except:
                return str(v)

        view["SMA9_print"] = view["SMA9"].map(fmt_sma)

        # 5) Build answer text đúng tinh thần expected
        header = (
            f"Dưới đây là bảng tính SMA9 (Simple Moving Average 9 ngày) "
            f"của mã {ticker_q10} trong 2 tuần gần đây với khung thời gian 1 ngày:\n"
        )
        lines = []
        lines.append("Ngày        Giá mở cửa        Giá cao        Giá thấp        Giá đóng cửa        Khối lượng        SMA9")
        for _, r in view.iterrows():
            lines.append(
                f"{r['date']}        {r['open']}        {r['high']}        {r['low']}        "
                f"{r['close']}        {r['volume']}        {r['SMA9_print']}"
            )

        answer = header + "\n".join(lines)
        answer += "\nSMA9 bắt đầu có giá trị từ ngày thứ 9 trong chuỗi dữ liệu."

        # 6) Chuẩn hoá dữ liệu để trả JSON: loại hết NaN / inf trong data.rows
        df_out = df_q10[["date","open","high","low","close","volume","SMA9"]].copy()
        df_out["date"] = df_out["date"].astype(str)

        # convert NaN / inf / -inf -> None để JSON không lỗi
        df_out = df_out.replace({np.nan: None, np.inf: None, -np.inf: None})

        rows = df_out.to_dict(orient="records")

        return {
            "answer": answer,
            "data": {
                "ticker": ticker_q10,
                "resolution": "1D",
                "start": str(start_q10),
                "end": str(end_q10),
                "window": 9,
                "indicator": "SMA",
                "rows": rows
            }
        }



    # ===== Q11: SMA9 & SMA20 của mã X trong 2 tháng với timeframe 1D =====
    if (("sma9" in qlow or "sma 9" in qlow) and
        ("sma20" in qlow or "sma 20" in qlow) and
        ("2 tháng" in qlow or "hai tháng" in qlow) and
        ("1d" in qlow or "1 d" in qlow or "1 ngày" in qlow)):

        # 1) Lấy ticker
        ticker_q11 = parsed.get("ticker")
        if not ticker_q11:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB",
                    "EPS","NAV","ROE","ROA","YTD","TTM","SMA9","SMA20","SMA"}
            cands = [t for t in m_tk if t not in stop]
            ticker_q11 = cands[0] if cands else None
        if not ticker_q11:
            return {"answer": "Vui lòng nêu rõ mã chứng khoán, ví dụ: 'VIC'."}

        # 2) Khoảng thời gian: ~2 tháng gần đây (lấy rộng 60 ngày)
        today = dt.date.today()
        start_q11 = today - dt.timedelta(days=60)
        end_q11 = today

        df_q11 = client.fetch_trading_data(ticker_q11, start_q11, end_q11, "1D")
        if df_q11.empty:
            return {"answer": f"Không lấy được dữ liệu giá cho {ticker_q11} trong 2 tháng gần đây (khung 1D)."}

        # lọc chắc biên, sort theo ngày
        df_q11 = df_q11[(df_q11["date"] >= start_q11) & (df_q11["date"] <= end_q11)].copy()
        df_q11 = df_q11.sort_values("date").reset_index(drop=True)
        if df_q11.empty:
            return {"answer": f"Không có phiên giao dịch nào của {ticker_q11} trong 2 tháng gần đây."}

        # 3) Tính SMA9 & SMA20 trên giá đóng cửa
        df_q11["SMA9"] = sma(df_q11["close"], 9)
        df_q11["SMA20"] = sma(df_q11["close"], 20)

        # 4) View để in: toàn bộ chuỗi trong 2 tháng (không cắt 10 phiên)
        view = df_q11[["date","close","SMA9","SMA20"]].copy()

        # chuẩn ngày để in header
        start_print = str(view["date"].min())
        end_print   = str(view["date"].max())

        # Format để in đẹp: close & SMA thành VND (SMA NaN → "NaN")
        view["date"] = view["date"].astype(str)

        def fmt_price(v):
            try:
                return _fmt_vnd(v)
            except:
                return str(v)

        def fmt_sma(v):
            if pd.isna(v):
                return "NaN"
            try:
                return _fmt_vnd(v)
            except:
                return str(v)

        view["close_print"] = view["close"].map(fmt_price)
        view["SMA9_print"]  = view["SMA9"].map(fmt_sma)
        view["SMA20_print"] = view["SMA20"].map(fmt_sma)

        # 5) Build answer text giống expected
        header = (
            f"Dưới đây là bảng tính SMA9 và SMA20 của mã {ticker_q11} "
            f"trong 2 tháng gần đây với khung thời gian 1 ngày:\n"
        )
        lines = []
        lines.append("Ngày        Giá đóng cửa        SMA9        SMA20")
        for _, r in view.iterrows():
            lines.append(
                f"{r['date']}        {r['close_print']}        {r['SMA9_print']}        {r['SMA20_print']}"
            )

        answer = header + "\n".join(lines)

        # 6) Chuẩn hoá dữ liệu để trả JSON: loại hết NaN / inf trong data.rows
        df_out = df_q11[["date","close","SMA9","SMA20"]].copy()
        df_out["date"] = df_out["date"].astype(str)
        df_out = df_out.replace({np.nan: None, np.inf: None, -np.inf: None})
        rows = df_out.to_dict(orient="records")

        # Thêm note về vị trí bắt đầu SMA9 & SMA20
        answer += (
            "\nSMA9 bắt đầu có giá trị từ ngày thứ 9 trong chuỗi dữ liệu, "
            "và SMA20 từ ngày thứ 20."
        )

        return {
            "answer": answer,
            "data": {
                "ticker": ticker_q11,
                "resolution": "1D",
                "start": start_print,
                "end": end_print,
                "windows": [9, 20],
                "indicator": "SMA",
                "rows": rows
            }
        }


    # ===== Q12: RSI14 của mã X trong 1 tuần với timeframe 1m =====
    if (("rsi14" in qlow or "rsi 14" in qlow or "rsi" in qlow) and
        ("1 tuần" in qlow or "một tuần" in qlow or "7 ngày" in qlow) and
        ("1m" in qlow or "1 m" in qlow or "1 phút" in qlow)):

        # 1) Lấy ticker
        ticker_q12 = parsed.get("ticker")
        if not ticker_q12:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA",
                    "PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
            cands = [t for t in m_tk if t not in stop]
            ticker_q12 = cands[0] if cands else None

        if not ticker_q12:
            return {"answer": "Vui lòng cung cấp mã chứng khoán, ví dụ: 'TCB'."}

        # 2) Thời gian: 1 tuần gần đây
        end_q12 = dt.datetime.now()
        start_q12 = end_q12 - dt.timedelta(days=7)

        # 3) Lấy dữ liệu 1-minute từ TradingView
        df_q12 = tv_client.fetch_1m(symbol=ticker_q12, exchange="HOSE", since_days=7)

        if df_q12.empty:
            return {"answer": f"Không lấy được dữ liệu 1m của {ticker_q12} trong 1 tuần gần đây (TradingView)."}

        # Lọc đúng khoảng thời gian 7 ngày gần đây
        df_q12 = df_q12[(df_q12["date"] >= start_q12) & (df_q12["date"] <= end_q12)].copy()
        df_q12 = df_q12.sort_values("date").reset_index(drop=True)

        if df_q12.empty:
            return {"answer": f"Không có dữ liệu giao dịch 1m của {ticker_q12} trong 1 tuần gần đây."}

        # 4) Tính RSI14 trên giá đóng cửa
        df_q12["RSI14"] = rsi(df_q12["close"], 14)

        # 5) View in: chỉ lấy close + RSI14
        view = df_q12[["date","close","RSI14"]].copy()

        # Format datetime thành dạng 2025-11-04 13:01
        view["date_str"] = view["date"].dt.strftime("%Y-%m-%d %H:%M")

        # Format giá & RSI
        view["close_print"] = view["close"].map(_fmt_vnd)

        def fmt_rsi(v):
            if pd.isna(v):
                return "NaN"
            try:
                return f"{float(v):.2f}"
            except:
                return str(v)

        view["RSI14_print"] = view["RSI14"].map(fmt_rsi)

        # 6) Build text trả lời
        header = (
            f"Dưới đây là bảng tính RSI14 của mã {ticker_q12} "
            f"trong 1 tuần với khung thời gian 1 phút (một phần dữ liệu mẫu):\n"
        )

        lines = []
        lines.append("Thời gian        Giá đóng cửa        RSI14")

        # Chỉ in <40 dòng đầu + ... + 5 dòng cuối (giống expected)
        if len(view) > 80:
            head = view.head(40)
            tail = view.tail(5)
            for _, r in head.iterrows():
                lines.append(f"{r['date_str']}        {r['close_print']}        {r['RSI14_print']}")
            lines.append("...        ...        ...")
            for _, r in tail.iterrows():
                lines.append(f"{r['date_str']}        {r['close_print']}        {r['RSI14_print']}")
        else:
            for _, r in view.iterrows():
                lines.append(f"{r['date_str']}        {r['close_print']}        {r['RSI14_print']}")

        answer = header + "\n".join(lines)

        # 7) Chuẩn hoá data để trả JSON (không để NaN/infinite)
        df_out = df_q12[["date","close","RSI14"]].copy()
        df_out["date"] = df_out["date"].astype(str)
        df_out = df_out.replace({np.nan: None, np.inf: None, -np.inf: None})
        rows = df_out.to_dict(orient="records")

        return {
            "answer": answer,
            "data": {
                "ticker": ticker_q12,
                "resolution": "1m",
                "start": str(start_q12),
                "end": str(end_q12),
                "window": 14,
                "indicator": "RSI",
                "rows": rows
            }
        }

    # ===== Q13: SMA9 & SMA20 của mã X từ đầu tháng N đến nay theo khung 1m =====
    # ===== Q13: SMA9 & SMA20 của mã X từ đầu tháng N đến nay theo khung 1m =====
    if (("sma9" in qlow or "sma 9" in qlow) and
        ("sma20" in qlow or "sma 20" in qlow) and
        ("1m" in qlow or "1 m" in qlow or "1 phút" in qlow) and
        ("đầu tháng" in qlow or "từ đầu tháng" in qlow)):

        # 1) Lấy ticker
        ticker_q13 = parsed.get("ticker")
        if not ticker_q13:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA",
                    "PE","PB","EPS","NAV","ROE","ROA","YTD","TTM",
                    "SMA9","SMA20","SMA"}
            cands = [t for t in m_tk if t not in stop]
            ticker_q13 = cands[0] if cands else None

        if not ticker_q13:
            return {"answer": "Vui lòng nêu rõ mã chứng khoán, ví dụ: 'TCB'."}

        # 2) Xác định 'đầu tháng' (vd: đầu tháng 11 -> 2025-11-01)
        today = dt.datetime.now()
        year = today.year

        m = re.search(r"đầu\s*tháng\s*(\d{1,2})", qlow)
        if m:
            month = int(m.group(1))
        else:
            month = today.month  # nếu chỉ nói 'đầu tháng' thì hiểu là tháng hiện tại

        start_q13 = dt.datetime(year, month, 1, 0, 0)
        end_q13 = today

        # Ước lượng số ngày cần lấy cho TradingView
        days_span = max(1, (end_q13.date() - start_q13.date()).days + 2)

        # 3) Lấy dữ liệu 1-minute từ TradingView
        df_q13 = tv_client.fetch_1m(symbol=ticker_q13, exchange="HOSE", since_days=days_span)
        if df_q13.empty:
            return {"answer": f"Không lấy được dữ liệu 1m của {ticker_q13} từ đầu tháng đến nay (TradingView)."}

        # Filter đúng từ đầu tháng tới hiện tại
        df_q13 = df_q13[(df_q13["date"] >= start_q13) & (df_q13["date"] <= end_q13)].copy()
        df_q13 = df_q13.sort_values("date").reset_index(drop=True)

        if df_q13.empty:
            return {"answer": f"Không có dữ liệu giao dịch 1m của {ticker_q13} từ đầu tháng đến nay."}

        # 4) Tính SMA9 & SMA20 trên giá đóng cửa
        df_q13["SMA9"] = sma(df_q13["close"], 9)
        df_q13["SMA20"] = sma(df_q13["close"], 20)

        # 5) View để in: dùng full chuỗi rồi cắt đầu + cuối (vì dữ liệu rất lớn)
        view = df_q13[["date","close","SMA9","SMA20"]].copy()

        # Format thời gian: 2025-11-03 09:15
        view["time_str"] = view["date"].dt.strftime("%Y-%m-%d %H:%M")

        # Format giá & SMA
        def fmt_price(v):
            try:
                return _fmt_vnd(v)
            except:
                return str(v)

        def fmt_sma(v):
            if pd.isna(v):
                return "NaN"
            try:
                # 2 chữ số thập phân, không ép thousands cho SMA
                return f"{float(v):.2f}"
            except:
                return str(v)

        view["close_print"] = view["close"].map(fmt_price)
        view["SMA9_print"]  = view["SMA9"].map(fmt_sma)
        view["SMA20_print"] = view["SMA20"].map(fmt_sma)

        # 6) Build answer text: chỉ in một phần dữ liệu mẫu
        header = (
            f"Dưới đây là bảng tính SMA9 và SMA20 của mã {ticker_q13} "
            f"từ đầu tháng đến nay với khung thời gian 1 phút (một phần dữ liệu mẫu):\n"
        )

        lines = []
        lines.append("Thời gian        Giá đóng cửa        SMA9        SMA20")

        n = len(view)
        if n > 80:
            head = view.head(40)
            tail = view.tail(5)
            for _, r in head.iterrows():
                lines.append(
                    f"{r['time_str']}        {r['close_print']}        {r['SMA9_print']}        {r['SMA20_print']}"
                )
            lines.append("...        ...        ...        ...")
            for _, r in tail.iterrows():
                lines.append(
                    f"{r['time_str']}        {r['close_print']}        {r['SMA9_print']}        {r['SMA20_print']}"
                )
        else:
            for _, r in view.iterrows():
                lines.append(
                    f"{r['time_str']}        {r['close_print']}        {r['SMA9_print']}        {r['SMA20_print']}"
                )

        answer = header + "\n".join(lines)

        # 7) Chuẩn hoá data để trả JSON (không để NaN/inf)
        df_out = df_q13[["date","close","SMA9","SMA20"]].copy()
        df_out["date"] = df_out["date"].astype(str)
        df_out = df_out.replace({np.nan: None, np.inf: None, -np.inf: None})
        rows = df_out.to_dict(orient="records")

        return {
            "answer": answer,
            "data": {
                "ticker": ticker_q13,
                "resolution": "1m",
                "start": str(start_q13),
                "end": str(end_q13),
                "windows": [9, 20],
                "indicator": "SMA",
                "rows": rows
            }
        }




    # ===== Q3: So sánh "giá mở cửa thấp nhất trong 10 ngày qua" giữa nhiều mã =====
    qlow = q.lower()
    if ("mở cửa" in qlow or "open" in qlow) and "thấp nhất" in qlow and "10 ngày" in qlow:
        # Bắt danh sách ticker (2–5 ký tự in hoa), loại trừ từ viết tắt kỹ thuật
        stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
        tickers = re.findall(r"\b([A-Z]{2,5})\b", q)
        tickers = [t for t in tickers if t not in stop]
        tickers = list(dict.fromkeys(tickers))  # giữ thứ tự, bỏ trùng

        if len(tickers) >= 2:
            # Lấy rộng ~30 ngày rồi cắt đúng 10 phiên giao dịch gần nhất
            today = dt.date.today()
            start_cmp = today - dt.timedelta(days=30)
            end_cmp = today

            results = []
            for tk in tickers:
                df_i = client.fetch_trading_data(tk, start_cmp, end_cmp, "1D")
                # lọc chắc biên & sắp xếp
                if not df_i.empty:
                    df_i = df_i[(df_i["date"] >= start_cmp) & (df_i["date"] <= end_cmp)].sort_values("date")
                    df_i = df_i.tail(10)  # đúng 10 phiên gần nhất
                if df_i.empty or "open" not in df_i:
                    results.append((tk, None))
                    continue
                min_open = float(df_i["open"].min())
                results.append((tk, min_open))

            # Nếu tất cả rỗng -> trả thông báo
            if all(v is None for _, v in results):
                return {"answer": "Không lấy được dữ liệu để so sánh trong 10 ngày qua cho các mã: " + ", ".join(tickers)}

            # In chi tiết và kết luận
            lines = ["Chi tiết giá mở cửa thấp nhất trong 10 ngày qua của từng mã như sau:\n"]
            for tk, v in results:
                if v is None:
                    lines.append(f"Mã {tk}: (không có dữ liệu)")
                else:
                    lines.append(f"Mã {tk}: {_fmt_vnd(v)} VND")

            # tìm mã thấp nhất (bỏ None)
            valid = [(tk, v) for tk, v in results if v is not None]
            lowest_tk, lowest_val = min(valid, key=lambda x: x[1])
            lines.append(f"Như vậy, trong các mã {', '.join(tickers)}, {lowest_tk} có giá mở cửa thấp nhất trong 10 ngày qua.")

            return {
                "answer": "\n".join(lines),
                "data": {
                    "tickers": tickers,
                    "window": "last_10_sessions_1D",
                    "metric": "min_open",
                    "rows": [{"ticker": tk, "min_open": (None if v is None else _fmt_vnd(v))} for tk, v in results]
                }
            }

    # ===== Q4: Tổng khối lượng 1 tuần gần đây (VIC, v.v.) =====
    qlow = q.lower()
    if (("tổng" in qlow or "sum" in qlow) and ("khối lượng" in qlow or "volume" in qlow)) and ("tuần" in qlow or "7 ngày" in qlow):
        # Bắt ticker từ câu (2–5 ký tự in hoa, loại trừ từ kỹ thuật)
        stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
        import re as _re
        toks = _re.findall(r"\b([A-Z]{2,5})\b", q)
        toks = [t for t in toks if t not in stop]
        ticker_agg = toks[-1] if toks else None
        if not ticker_agg:
            return {"answer": "Chưa xác định được mã chứng khoán. Vui lòng nêu rõ, ví dụ: 'VIC'."}

        today = dt.date.today()
        # Lấy rộng 14 ngày để đảm bảo đủ phiên giao dịch rồi cắt 7 ngày gần đây
        start_wide = today - dt.timedelta(days=14)
        end_wide   = today
        dfw = client.fetch_trading_data(ticker_agg, start_wide, end_wide, "1D")
        if dfw.empty or "volume" not in dfw:
            return {"answer": f"Không lấy được dữ liệu khối lượng cho {ticker_agg} trong 1 tuần gần đây."}

        # Cắt đúng 7 ngày gần đây theo ngày lịch (not trading-days)
        start_7 = today - dt.timedelta(days=7)
        dfw = dfw[(dfw["date"] >= start_7) & (dfw["date"] <= end_wide)].sort_values("date")
        if dfw.empty:
            return {"answer": f"Không có phiên giao dịch của {ticker_agg} trong 1 tuần gần đây."}

        total_vol = int(dfw["volume"].sum())
        # chuẩn bị bảng ngày - volume để hiển thị
        view = dfw[["date","volume"]].copy()
        view["date"] = view["date"].astype(str)
        view["volume"] = view["volume"].map(lambda x: f"{int(x):,}".replace(",","."))

        start_print = str(dfw["date"].min())
        end_print   = str(dfw["date"].max())
        total_print = f"{total_vol:,}".replace(",", ".")

        lines = []
        lines.append(f"Tổng khối lượng giao dịch của mã {ticker_agg} trong 1 tuần gần đây ({start_print} → {end_print}): **{total_print}** cổ phiếu.\n")
        lines.append("Chi tiết theo ngày:")
        for _, r in view.iterrows():
            lines.append(f"- {r['date']}: {r['volume']}")

        return {
            "answer": "\n".join(lines),
            "data": {
                "ticker": ticker_agg,
                "window": "last_7_days",
                "start": start_print,
                "end": end_print,
                "total_volume": total_vol,
                "rows": dfw[["date","volume"]].to_dict(orient="records")
            }
        }
    # ===== Q5: So sánh khối lượng giao dịch của 2 mã trong 2 tuần gần đây =====
    if ("so sánh" in qlow or "compare" in qlow) and ("khối lượng" in qlow or "volume" in qlow) and ("2 tuần" in qlow or "hai tuần" in qlow):
        stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
        import re as _re
        toks = _re.findall(r"\b([A-Z]{2,5})\b", q)
        toks = [t for t in toks if t not in stop]
        if len(toks) < 2:
            return {"answer": "Vui lòng nêu rõ ít nhất hai mã để so sánh, ví dụ: 'VIC và HPG'."}
        tk1, tk2 = toks[:2]

        today = dt.date.today()
        start_2w = today - dt.timedelta(days=14)
        end_2w = today

        df1 = client.fetch_trading_data(tk1, start_2w, end_2w, "1D")
        df2 = client.fetch_trading_data(tk2, start_2w, end_2w, "1D")

        if df1.empty or df2.empty:
            return {"answer": f"Không lấy được đủ dữ liệu khối lượng cho {tk1} và {tk2} trong 2 tuần gần đây."}

        # Chuẩn hoá và merge theo ngày
        df1 = df1[["date", "volume"]].rename(columns={"volume": f"volume_{tk1}"}).sort_values("date")
        df2 = df2[["date", "volume"]].rename(columns={"volume": f"volume_{tk2}"}).sort_values("date")
        merged = pd.merge(df1, df2, on="date", how="outer").sort_values("date")
        merged = merged[(merged["date"] >= start_2w) & (merged["date"] <= end_2w)]
        merged = merged.tail(10).copy()  # 10 phiên gần nhất

        # Format số đẹp
        merged["date"] = merged["date"].astype(str)
        for c in [f"volume_{tk1}", f"volume_{tk2}"]:
            if c in merged:
                merged[c] = merged[c].map(lambda x: f"{int(x):,}".replace(",", ".") if pd.notna(x) else "")

        start_print = str(merged["date"].min())
        end_print = str(merged["date"].max())

        # Build text answer
        lines = [f"Dưới đây là bảng so sánh khối lượng giao dịch của mã {tk1} và {tk2} trong 2 tuần gần đây:\n"]
        lines.append(f"Ngày        Khối lượng {tk1}        Khối lượng {tk2}")
        for _, r in merged.iterrows():
            lines.append(f"{r['date']}        {r.get(f'volume_{tk1}','')}        {r.get(f'volume_{tk2}','')}")

        return {
            "answer": "\n".join(lines),
            "data": {
                "tickers": [tk1, tk2],
                "window": "last_2_weeks",
                "start": start_print,
                "end": end_print,
                "rows": merged.to_dict(orient="records")
            }
        }

    # ===== Q9: Toàn bộ tên các lãnh đạo đang làm việc của <TICKER> =====
    if ("tên" in qlow) and ("lãnh đạo" in qlow or "ban lãnh đạo" in qlow) and ("đang làm việc" in qlow):
        # 1) Lấy ticker
        ticker_mgr = parsed.get("ticker")
        if not ticker_mgr:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
            cands = [t for t in m_tk if t not in stop]
            ticker_mgr = cands[0] if cands else None
        if not ticker_mgr:
            return {"answer": "Vui lòng cung cấp mã chứng khoán, ví dụ: 'VCB'."}

        # 2) Lấy officers
        df_mgr = client.company_officers(ticker_mgr)
        if df_mgr.empty:
            return {"answer": f"Không lấy được danh sách lãnh đạo đang làm việc của {ticker_mgr} (nguồn VCI)."}

        # 3) Lọc 'đang làm việc' nếu có cột type
        if "type" in df_mgr.columns:
            df_mgr = df_mgr[df_mgr["type"].str.contains("đang", case=False, na=False)]
        if df_mgr.empty:
            return {"answer": f"Hiện không có bản ghi nào về lãnh đạo đang làm việc của {ticker_mgr}."}

        # 4) Lấy danh sách tên
        if "officer_name" not in df_mgr.columns:
            return {"answer": f"Dữ liệu lãnh đạo của {ticker_mgr} không có cột officer_name phù hợp để liệt kê tên."}

        names = [str(x).strip() for x in df_mgr["officer_name"].dropna().tolist()]
        # bỏ trùng, giữ thứ tự
        names = list(dict.fromkeys([n for n in names if n]))

        if not names:
            return {"answer": f"Không trích xuất được tên lãnh đạo đang làm việc của {ticker_mgr}."}

        names_str = ", ".join(names)
        answer = f"Tên các lãnh đạo đang làm việc của {ticker_mgr}: {names_str}"

        return {
            "answer": answer,
            "data": {
                "ticker": ticker_mgr,
                "source": "VCI",
                "leaders": names,
            }
        }

    # ===== Q6: Danh sách TOP N cổ đông lớn của <TICKER> =====
    qlow = q.lower()
    if ("cổ đông lớn" in qlow) or ("shareholder" in qlow) or ("major holder" in qlow):
        # 1) Lấy ticker
        ticker_cd = parsed.get("ticker")
        if not ticker_cd:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
            cands = [t for t in m_tk if t not in stop]
            ticker_cd = cands[0] if cands else None
        if not ticker_cd:
            return {"answer": "Vui lòng cung cấp mã chứng khoán, ví dụ: 'VCB'."}

        # 2) Bắt số N (Top N). Mặc định 10 nếu không nêu.
        # Hỗ trợ các dạng: "Top 5", "Danh sách 5 cổ đông lớn", "5 cổ đông lớn", "top5"
        N = _extract_top_n(q, default=10)

        mN = re.search(r"(?:top\\s*|danh\\s*sách\\s*)?(\\d{1,2})\\s*(?:cổ\\s*đông|co\\s*dong)", qlow)
        if not mN:
            mN = re.search(r"top\\s*(\\d{1,2})", qlow)
        if mN:
            try:
                N = max(1, min(50, int(mN.group(1))))  # giới hạn an toàn
            except:
                pass

        # 3) Lấy dữ liệu cổ đông từ VnStock (VCI), đã sort theo tỷ lệ sở hữu giảm dần trong client
        df_sh = client.company_shareholders(ticker_cd)
        if df_sh.empty:
            return {"answer": f"Chưa lấy được danh sách cổ đông lớn của {ticker_cd} (nguồn VCI)."}

        view = df_sh.head(N).copy()

        # 4) Format số đẹp
        if "quantity" in view:
            view["quantity"] = view["quantity"].map(lambda x: f"{int(x):,}".replace(",","."))

        # 5) Build text giống expected
        header = f"Danh sách {min(N, len(df_sh))} cổ đông lớn nhất của {ticker_cd}:\n"
        lines = ["     id                   share_holder         quantity         share_own_percent                  update_date"]
        for _, r in view.iterrows():
            lines.append(
                f"{str(r.get('id','')):>10}  "
                f"{str(r.get('share_holder','')):<35}  "
                f"{str(r.get('quantity','')):>12}           "
                f"{r.get('share_own_percent','')}  "
                f"{r.get('update_date','')}"
            )

        return {
            "answer": header + "\n".join(lines),
            "data": {
                "ticker": ticker_cd,
                "source": "VCI",
                "top_n": N,
                "rows": view.to_dict(orient="records")
            }
        }

    # ===== Q7: Danh sách (TOP N) ban lãnh đạo đang làm việc của <TICKER> =====
    # ===== Q7: Danh sách (TOP N) ban lãnh đạo đang làm việc của <TICKER> =====
    if ("ban lãnh đạo" in qlow or "officer" in qlow or "hội đồng quản trị" in qlow):
        # 1️⃣ Lấy mã chứng khoán
        ticker_mgr = parsed.get("ticker")
        if not ticker_mgr:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
            cands = [t for t in m_tk if t not in stop]
            ticker_mgr = cands[0] if cands else None
        if not ticker_mgr:
            return {"answer": "Vui lòng cung cấp mã chứng khoán, ví dụ: 'VCB'."}

        # 2️⃣ Bắt N (top 5, top3, 3 ban lãnh đạo, ...)
        N = _extract_top_n(q, default=10)

        # 3️⃣ Lấy dữ liệu officers từ VnStock (nguồn VCI)
        df_mgr = client.company_officers(ticker_mgr)
        if df_mgr.empty:
            return {"answer": f"Không lấy được danh sách ban lãnh đạo của {ticker_mgr} (nguồn VCI)."}

        # 4️⃣ Lọc "đang làm việc" nếu có cột type
        if "type" in df_mgr.columns:
            df_mgr = df_mgr[df_mgr["type"].str.contains("đang", case=False, na=False)]

        # 5️⃣ Lấy top N theo tỷ lệ sở hữu (nếu có)
        sort_col = "officer_own_percent" if "officer_own_percent" in df_mgr.columns else None
        if sort_col:
            view = df_mgr.sort_values(sort_col, ascending=False).head(N).copy()
        else:
            view = df_mgr.head(N).copy()

        # 6️⃣ Format số lượng cho đẹp
        if "quantity" in view:
            view["quantity"] = view["quantity"].map(lambda x: f"{int(x):,}".replace(",", "."))

        # 7️⃣ Nếu cột type trống → gán “đang làm việc” mặc định
        if "type" in view:
            view["type"] = view["type"].fillna("đang làm việc")
        else:
            view["type"] = "đang làm việc"

        # 8️⃣ Build text output
        header = f"Danh sách top {min(N, len(view))} ban lãnh đạo đang làm việc của {ticker_mgr}:\n"
        cols = ["d","officer_name","officer_position","position_short_name","update_date","officer_own_percent","quantity","type"]
        lines = ["  ".join(cols)]
        for _, r in view.iterrows():
            row_vals = [str(r.get(c, "")) for c in cols]
            lines.append("  ".join(row_vals))

        return {
            "answer": header + "\n" + "\n".join(lines),
            "data": {
                "ticker": ticker_mgr,
                "source": "VCI",
                "top_n": N,
                "rows": view.to_dict(orient="records")
            }
        }

    # ===== Q8: Các công ty con / liên kết của <TICKER> (Top K) =====
    if ("công ty con" in qlow) or ("subsidiary" in qlow) or ("công ty liên kết" in qlow):
        # 1) Lấy ticker
        ticker_rel = parsed.get("ticker")
        if not ticker_rel:
            m_tk = re.findall(r"\b([A-Z]{2,5})\b", q)
            stop = {"OHLCV","SMA","EMA","RSI","MACD","BB","VWAP","MA","PE","PB","EPS","NAV","ROE","ROA","YTD","TTM"}
            cands = [t for t in m_tk if t not in stop]
            ticker_rel = cands[0] if cands else None
        if not ticker_rel:
            return {"answer": "Vui lòng cung cấp mã chứng khoán, ví dụ: 'VCB'."}

        # 2) Top K
        N = _extract_top_n(q, default=10)

        # 3) Lấy dữ liệu đã chuẩn hoá: id, sub_organ_code, ownership_percent, organ_name, type
        df_rel = client.company_subsidiaries(ticker_rel)
        if df_rel.empty:
            return {"answer": f"Không lấy được danh sách công ty con/liên kết của {ticker_rel} (nguồn VCI)."}

        # 4) Lọc theo yêu cầu:
        #    - Nếu câu hỏi nhấn mạnh "công ty con" -> chỉ lấy công ty con (ownership >= 50%)
        #    - Nếu nhấn "công ty liên kết" -> chỉ lấy công ty liên kết
        want_sub  = "công ty con" in qlow or "subsidiary" in qlow
        want_asso = "công ty liên kết" in qlow

        if want_sub and not want_asso:
            df_rel = df_rel[df_rel["type"] == "công ty con"]
            header_type = "công ty con"
        elif want_asso and not want_sub:
            df_rel = df_rel[df_rel["type"] == "công ty liên kết"]
            header_type = "công ty liên kết"
        else:
            header_type = "công ty con / liên kết"

        if df_rel.empty:
            return {"answer": f"Không có bản ghi phù hợp cho {ticker_rel} với điều kiện lọc hiện tại."}

        view = df_rel.head(N).copy()

        # 5) Build text đúng format expected:
        #    id | sub_organ_code | ownership_percent | organ_name | type
        header = f"Danh sách {min(N, len(df_rel))} {header_type} của {ticker_rel}:\n"
        lines = []
        lines.append("id         sub_organ_code  ownership_percent  organ_name                                      type")

        for _, r in view.reset_index(drop=True).iterrows():
            _id   = str(r.get("id",""))
            _code = str(r.get("sub_organ_code","") or "")
            _own  = "" if pd.isna(r.get("ownership_percent")) else str(r.get("ownership_percent"))
            _name = str(r.get("organ_name","") or "")
            _type = str(r.get("type","") or "")
            lines.append(
                f"{_id:<10}  {_code:<14}  {_own:<17}  {_name:<50}  {_type}"
            )

        return {
            "answer": header + "\n" + "\n".join(lines),
            "data": {
                "ticker": ticker_rel,
                "source": "VCI",
                "top_n": N,
                "rows": view.to_dict(orient="records")
            }
        }







    if parsed["intent"] == "company_info":
        info = client.company_info(parsed["ticker"] or "")
        nice = _pretty_company(info)
        return {"answer": nice, "data": info}

    ticker = parsed["ticker"]
    if not ticker:
        return {"answer": "Mình chưa thấy mã chứng khoán trong câu hỏi. Vui lòng nêu rõ, ví dụ: 'VCB', 'FPT'."}

    start, end = parsed["start"], parsed["end"]
    if not start or not end: start, end = _default_range(parsed["resolution"])

    # --- Fix cứng cho cụm "đầu tháng ..." (tháng hiện tại hoặc tháng nêu ra) ---
    t = q.lower()
    m = re.search(r"đầu\\s*tháng\\s*(\\d{1,2})", t)  # vd: "đầu tháng 11"
    if m:
        month = int(m.group(1))
        year = dt.date.today().year
        start = dt.date(year, month, 1)
    elif "đầu tháng" in t:  # vd: "đầu tháng" (không ghi số) -> tháng hiện tại
        today = dt.date.today()
        start = dt.date(today.year, today.month, 1)
    # giữ nguyên 'end' như đã parse/hoặc default


    df = client.fetch_trading_data(ticker, start, end, parsed["resolution"])
    if df.empty:
        return {"answer": f"Không lấy được dữ liệu giá cho {ticker} trong khoảng {start} → {end} (khung {parsed['resolution']})."}

    df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    df = df.sort_values("date").reset_index(drop=True)
    if df.empty:
        return {"answer": f"Không có phiên giao dịch nào của {ticker} trong đúng khoảng {start} → {end} (khung {parsed['resolution']})."}

    indicator, window = parsed["indicator"], parsed["window"]
    extra_line = ""
    if indicator == "SMA":
        df[f"SMA_{window}"] = sma(df["close"], window)
        last = df.dropna(subset=[f"SMA_{window}"]).iloc[-1][f"SMA_{window}"]
        extra_line = f"\nSMA({window}) gần nhất: {_fmt_vnd(last)} VND."
    elif indicator == "RSI":
        df[f"RSI_{window}"] = rsi(df["close"], window)
        last = df.dropna(subset=[f"RSI_{window}"]).iloc[-1][f"RSI_{window}"]
        extra_line = f"\nRSI({window}) gần nhất: {last:.2f}."

        # --- Hiển thị: xác định cột cần in ---
    # Nếu người dùng nói "OHLCV", coi như yêu cầu đủ 5 cột
    need_close_only = any(k in q.lower() for k in ["giá đóng","đóng cửa","close"])
    need_full_ohlcv = "ohlcv" in q.lower()
    show_cols = ["date","close"] if (need_close_only and not need_full_ohlcv) else ["date","open","high","low","close","volume"]

    # --- Lấy đúng 10 phiên giao dịch gần nhất ---
    view = df[show_cols].dropna(subset=["date"]).copy()
    view = view.sort_values("date").tail(10)  # CHỈ 10 phiên gần nhất

    # --- Đồng bộ lại ngày hiển thị theo dữ liệu thực tế đã cắt ---
    start_print = str(view["date"].min())
    end_print   = str(view["date"].max())

    # # --- Format số đẹp (VND & Volume) ---
    # view["date"] = view["date"].astype(str)
    # for col in ["open","high","low","close"]:
    #     if col in view:
    #         view[col] = view[col].map(_fmt_vnd)
    # if "volume" in view:
    #     view["volume"] = view["volume"].map(lambda x: f"{int(x):,}".replace(",","."))

    # # --- Ghép answer dạng văn bản ---
    # header = f"Dưới đây là {'giá đóng cửa' if (need_close_only and not need_full_ohlcv) else 'dữ liệu OHLCV'} của mã {ticker} từ {start_print} đến {end_print} theo khung {parsed['resolution']}:\n"

    # --- Format ngày/giờ cho đẹp ---
    is_intraday = parsed["resolution"].lower().endswith("m") or parsed["resolution"].upper() == "1H"

    # đảm bảo là datetime để format
    view["date"] = pd.to_datetime(view["date"], errors="coerce")

    if is_intraday:
        # 1m, 5m, 15m, 30m, 1H -> giữ cả giờ:phút
        view["date"] = view["date"].dt.strftime("%Y-%m-%d %H:%M")
    else:
        # daily/weekly/monthly -> chỉ ngày
        view["date"] = view["date"].dt.strftime("%Y-%m-%d")

    # --- Format số đẹp (VND & Volume) ---
    for col in ["open","high","low","close"]:
        if col in view:
            view[col] = view[col].map(_fmt_vnd)
    if "volume" in view:
        view["volume"] = view["volume"].map(lambda x: f"{int(x):,}".replace(",","."))

    # --- Ghép answer dạng văn bản ---
    header = (
        f"Dưới đây là "
        f"{'giá đóng cửa' if (need_close_only and not need_full_ohlcv) else 'dữ liệu OHLCV'} "
        f"của mã {ticker} từ {start_print} đến {end_print} theo khung {parsed['resolution']}:\n"
    )

    
    lines = []
    if (need_close_only and not need_full_ohlcv):
        lines.append("Ngày        Giá đóng cửa (VND)")
        for _, r in view.iterrows():
            lines.append(f"{r['date']}        {r['close']}")
    else:
        lines.append("Ngày        Mở cửa        Cao nhất        Thấp nhất        Đóng cửa        Khối lượng")
        for _, r in view.iterrows():
            lines.append(f"{r['date']}        {r.get('open','')}        {r.get('high','')}        {r.get('low','')}        {r.get('close','')}        {r.get('volume','')}")

    answer = header + "\n".join(lines) + extra_line

    # --- Trả data đúng 10 phiên đã cắt ---
    return {
        "answer": answer,
        "data": {
            "ticker": ticker,
            "resolution": parsed['resolution'],
            "start": start_print,
            "end": end_print,
            "rows": view.to_dict(orient="records")
        }
    }



def _clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("\xa0", " ")            # xoá non-breaking space
    s = re.sub(r"\s+", " ", s).strip()    # gom khoảng trắng
    return s

def _pretty_company(info: dict) -> str:
    # Lấy field nếu có; nếu không, để trống
    ticker = info.get("ticker","")
    name = info.get("company_name") or info.get("companyName") or info.get("org_name_vi") or info.get("org_name_en") or ""
    exchange = info.get("exchange") or info.get("exchange_name") or info.get("floor") or ""
    industry = info.get("industry") or info.get("industry_name") or info.get("icb_name") or ""
    website = info.get("website") or info.get("company_website") or ""
    listed = info.get("listed_date") or info.get("listing_date") or info.get("first_trade_date") or ""
    profile = info.get("company_profile") or info.get("profile") or info.get("description") or ""
    history = info.get("history_dev") or info.get("history") or ""

    # Rút gọn mô tả (400 ký tự)
    prof_short = _clean_text(profile)
    if len(prof_short) > 400:
        prof_short = prof_short[:400].rstrip() + "…"

    # Rút gọn lịch sử (1–2 mốc đầu)
    history = _clean_text(history)
    if history:
        # tách theo dấu ; hoặc .
        parts = re.split(r"[;•\.\n]+", history)
        history_short = " · ".join([p.strip() for p in parts if p.strip()][:2])
    else:
        history_short = ""

    lines = []
    lines.append(f"**Thông tin doanh nghiệp – {ticker}**")
    if name:     lines.append(f"- Tên công ty: {name}")
    if exchange: lines.append(f"- Sàn giao dịch: {exchange}")
    if industry: lines.append(f"- Ngành: {industry}")
    if listed:   lines.append(f"- Ngày niêm yết: {listed}")
    if website:  lines.append(f"- Website: {website}")
    if prof_short:   lines.append(f"- Mô tả: {prof_short}")
    if history_short:lines.append(f"- Mốc lịch sử: {history_short}")
    return "\n".join(lines) if lines else f"Thông tin doanh nghiệp cho mã {ticker} chưa đầy đủ."
from fastapi.staticfiles import StaticFiles
app.mount("/ui", StaticFiles(directory="public", html=True), name="ui")

# (tuỳ chọn) mở trang gốc / sẽ redirect sang /ui
from fastapi.responses import RedirectResponse
@app.get("/")
def root():
    return RedirectResponse(url="/ui")