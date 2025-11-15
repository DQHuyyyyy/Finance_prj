# tools/vnstock_client.py
from __future__ import annotations
import datetime as dt
from typing import Literal, Optional
import pandas as pd

from vnstock import Vnstock  # dùng giao diện làm việc chính

Resolution = Literal["1D", "1W", "1M"]

def _fmt_date(d: dt.date | dt.datetime) -> str:
    return (d.date() if isinstance(d, dt.datetime) else d).strftime("%Y-%m-%d")

def _canon_df(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hoá -> date, open, high, low, close, volume (bao phủ TCBS/VCI)
       và TỰ NHẬN DIỆN: nếu dữ liệu có time (không phải 00:00) thì giữ full datetime.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["date","open","high","low","close","volume"])

    cols = {c.lower(): c for c in df.columns}

    def pick(*cands):
        for c in cands:
            if c in df.columns:
                return c
            lc = c.lower()
            if lc in cols:
                return cols[lc]
        return None

    # ƯU TIÊN cột có time (intraday) trước, rồi mới tới cột chỉ có date
    datetime_col = pick("time", "timestamp", "datetime", "tradingTime", "trading_time")
    date_only_col = pick("date", "tradingDate", "reportDate", "t")

    if datetime_col:
        dt_series = pd.to_datetime(df[datetime_col], errors="coerce")
    elif date_only_col:
        dt_series = pd.to_datetime(df[date_only_col], errors="coerce")
    else:
        dt_series = None

    if dt_series is not None:
        # Nếu tất cả đều đúng 00:00 (daily) -> dùng date
        # Nếu có giờ/phút khác 00:00 (intraday) -> giữ nguyên datetime
        has_time = dt_series.dt.normalize().ne(dt_series).any()
        if has_time:
            date_series = dt_series           # intraday: 2025-11-13 09:15
        else:
            date_series = dt_series.dt.date   # daily: 2025-11-13
    else:
        date_series = None

    open_col  = pick("open","openPrice","o","priceOpen")
    high_col  = pick("high","highPrice","h","priceHigh")
    low_col   = pick("low","lowPrice","l","priceLow")
    close_col = pick("close","closePrice","lastPrice","matchedPrice","priceClose","c","matchPrice")
    vol_col   = pick("volume","nmVolume","matchedVolume","matchVolume",
                     "totalVolume","v","volumeMatch","volumeMatched")

    out = pd.DataFrame({
        "date":   date_series,
        "open":   df[open_col]   if open_col   else None,
        "high":   df[high_col]   if high_col   else None,
        "low":    df[low_col]    if low_col    else None,
        "close":  df[close_col]  if close_col  else None,
        "volume": df[vol_col]    if vol_col    else None,
    })

    # ép kiểu số
    for c in ["open","high","low","close","volume"]:
        if c in out and out[c] is not None:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    # lọc & sort
    out = out.dropna(subset=["date","close"]).sort_values("date").reset_index(drop=True)

    # --- AUTO-SCALE GIÁ: nếu nguồn trả theo 'nghìn đồng' (giá < 1,000) -> nhân 1,000 ---
    try:
        if out["close"].notna().any() and out["close"].max() < 1000:
            for c in ["open","high","low","close"]:
                if c in out and out[c].notna().any():
                    out[c] = (out[c] * 1000).round(0)
    except Exception:
        pass

    return out

class VnStockClient:
    """
    Chỉ dùng giao diện làm việc chính:
      stock = Vnstock().stock(symbol=..., source=...)
      - Giá:     stock.quote.history(start=..., end=..., resolution='1D')  # hoặc interval='1D'
      - Company: stock.company.profile() | stock.company.overview()
    """
    def __init__(self, source: str = "TCBS"):
        self.source = source

    # ---- Company Info qua stock.company ----
    def company_info(self, ticker: str) -> dict:
        t = (ticker or "").upper().strip()
        out = {"ticker": t, "source": self.source}
        if not t:
            out["error"] = "Chưa có mã chứng khoán."
            return out
        s = Vnstock().stock(symbol=t, source=self.source)

        # thử lần lượt profile/overview vì mỗi bản 1 khác
        for method in ("profile", "overview"):
            try:
                comp = getattr(s, "company")
                if hasattr(comp, method):
                    data = getattr(comp, method)()
                    if isinstance(data, dict) and data:
                        out.update(data)
                        return out
                    if hasattr(data, "to_dict"):
                        recs = data.to_dict(orient="records")
                        if recs:
                            out.update(recs[0])
                            return out
            except Exception:
                continue

        out["note"] = "Không tìm thấy hàm company.profile/overview phù hợp ở bản VnStock hiện tại."
        return out

    # ---- Giá lịch sử qua stock.quote.history ----
    # ---- Giá lịch sử qua stock.quote.history / intraday ----
    def fetch_trading_data(self, ticker, start_date, end_date, resolution="1D"):
        """
        Giá lịch sử OHLCV:

        - Với khung ngày/tuần/tháng (1D, 1W, 1M): dùng stock.quote.history(...) như cũ,
        rồi chuẩn hoá qua _canon_df.

        - Với khung 1m / 1h: dùng stock.quote.intraday() để lấy dữ liệu theo từng giao dịch,
        sau đó gom về nến 1 phút hoặc 1 giờ (open, high, low, close, volume).
        """
        from vnstock import Vnstock, Quote
        import pandas as pd
        import datetime as _dt

        t = (ticker or "").upper().strip()
        if not t:
            return pd.DataFrame(columns=["date","open","high","low","close","volume"])

        res = str(resolution).strip()

        # ============================================================
        # 1) TRƯỜNG HỢP INTRADAY: 1m / 1h  → lấy phiên gần nhất
        # ============================================================
        if res.lower() in ("1m", "1min", "1minute", "1h", "60m"):
            # 1m thì gom theo phút, 1h thì gom theo giờ
            if res.lower() in ("1m", "1min", "1minute"):
                freq = "min"   # floor theo phút
            else:
                freq = "H"     # floor theo giờ

            sources = [self.source]
            if self.source.upper() != "VCI":
                sources.append("VCI")

            for src in sources:
                try:
                    stk = Vnstock().stock(symbol=t, source=src)
                except Exception:
                    stk = None
                if stk is None:
                    continue

                # vnstock intraday: tick-by-tick của PHIÊN GẦN NHẤT
                try:
                    df = stk.quote.intraday()
                except Exception:
                    df = None

                if df is None or df.empty:
                    continue

                # Cần có time / price / volume
                if "time" not in df.columns or "price" not in df.columns or "volume" not in df.columns:
                    continue

                df = df.copy()
                dt_series = pd.to_datetime(df["time"], errors="coerce")

                # Bỏ timezone nếu có (tz-aware -> tz-naive)
                try:
                    if getattr(dt_series.dt, "tz", None) is not None:
                        dt_series = dt_series.dt.tz_localize(None)
                except Exception:
                    pass

                df["time"] = dt_series
                df = df.dropna(subset=["time", "price"])

                # 👉 Quan trọng: KHÔNG filter theo start/end nữa,
                # vì intraday chỉ là phiên gần nhất – filter sai là mất sạch.
                # Thay vào đó, nếu bạn muốn, có thể lọc theo ngày:
                # trade_date = df["time"].dt.date
                # df = df[(trade_date >= start_date) & (trade_date <= end_date)]

                # Gom thành nến 1m hoặc 1h
                df["bucket"] = df["time"].dt.floor(freq)

                grouped = (
                    df.groupby("bucket")
                    .agg(
                        open   = ("price", "first"),
                        high   = ("price", "max"),
                        low    = ("price", "min"),
                        close  = ("price", "last"),
                        volume = ("volume", "sum"),
                    )
                    .reset_index()
                    .rename(columns={"bucket": "date"})
                )

                for c in ["open","high","low","close","volume"]:
                    grouped[c] = pd.to_numeric(grouped[c], errors="coerce")

                grouped = (
                    grouped
                    .dropna(subset=["date","close"])
                    .sort_values("date")
                    .reset_index(drop=True)
                )

                return grouped[["date","open","high","low","close","volume"]]

            # Nếu tất cả nguồn intraday đều fail
            return pd.DataFrame(columns=["date","open","high","low","close","volume"])

        # ============================================================
        # 2) DAILY / WEEKLY / MONTHLY (1D, 1W, 1M) – giữ nguyên logic cũ
        # ============================================================
        s_str, e_str = _fmt_date(start_date), _fmt_date(end_date)

        if res.upper() == "1D":
            intervals_to_try = ["1D", "D", "1d"]
        elif res.upper() in {"1W", "1M"}:
            intervals_to_try = [res.upper()]
        else:
            intervals_to_try = [res]

        sources = [self.source]

        # 2.1) Vnstock().stock(...).quote.history(...)
        for src in sources:
            try:
                stk = Vnstock().stock(symbol=t, source=src)
            except Exception:
                stk = None

            if stk is None:
                continue

            for iv in intervals_to_try:
                try:
                    df = stk.quote.history(start=s_str, end=e_str, interval=iv)
                    if not isinstance(df, pd.DataFrame) or df.empty:
                        continue
                    cdf = _canon_df(df)
                    if not cdf.empty:
                        return cdf
                except TypeError:
                    try:
                        df = stk.quote.history(start=s_str, end=e_str, resolution=iv)
                        if not isinstance(df, pd.DataFrame) or df.empty:
                            continue
                        cdf = _canon_df(df)
                        if not cdf.empty:
                            return cdf
                    except Exception:
                        continue
                except Exception:
                    continue

        # 2.2) Quote(symbol, source).history(...)
        for src in sources:
            try:
                q = Quote(symbol=t, source=src)
            except Exception:
                q = None

            if q is None:
                continue

            for iv in intervals_to_try:
                try:
                    df = q.history(start=s_str, end=e_str, interval=iv)
                    if not isinstance(df, pd.DataFrame) or df.empty:
                        continue
                    cdf = _canon_df(df)
                    if not cdf.empty:
                        return cdf
                except TypeError:
                    try:
                        df = q.history(start=s_str, end=e_str, resolution=iv)
                        if not isinstance(df, pd.DataFrame) or df.empty:
                            continue
                        cdf = _canon_df(df)
                        if not cdf.empty:
                            return cdf
                    except Exception:
                        continue
                except Exception:
                    continue

        return pd.DataFrame(columns=["date","open","high","low","close","volume"])

# thêm vào cuối class VnStockClient
    def company_shareholders(self, ticker: str):
        """
        Trả về DataFrame cổ đông lớn (id, share_holder, quantity, share_own_percent, update_date)
        Ưu tiên dùng nguồn VCI theo tài liệu.
        """
        t = (ticker or "").upper().strip()
        if not t:
            return pd.DataFrame(columns=["id","share_holder","quantity","share_own_percent","update_date"])
        try:
            # dùng giao diện làm việc chính để thống nhất với phần còn lại
            stock = Vnstock().stock(symbol=t, source="VCI")   # cổ đông lớn: docs khuyến nghị VCI
            comp = getattr(stock, "company", None)
            if comp and hasattr(comp, "shareholders"):
                df = comp.shareholders()
                if isinstance(df, pd.DataFrame) and not df.empty:
                    # chuẩn kiểu dữ liệu
                    keep = ["id","share_holder","quantity","share_own_percent","update_date"]
                    df = df.loc[:, [c for c in keep if c in df.columns]].copy()
                    # ép kiểu và sort theo tỷ lệ sở hữu giảm dần
                    if "quantity" in df: df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
                    if "share_own_percent" in df: df["share_own_percent"] = pd.to_numeric(df["share_own_percent"], errors="coerce")
                    df = df.sort_values("share_own_percent", ascending=False)
                    return df.reset_index(drop=True)
        except Exception:
            pass
        return pd.DataFrame(columns=["id","share_holder","quantity","share_own_percent","update_date"])
    def company_officers(self, ticker: str):
        """
        Trả về DataFrame ban lãnh đạo (officers) của công ty.
        Bao gồm: officer_name, officer_position, position_short_name, update_date,
                 officer_own_percent, quantity, type
        """
        t = (ticker or "").upper().strip()
        if not t:
            return pd.DataFrame(columns=[
                "officer_name", "officer_position", "position_short_name",
                "update_date", "officer_own_percent", "quantity", "type"
            ])
        try:
            stock = Vnstock().stock(symbol=t, source="VCI")
            comp = getattr(stock, "company", None)
            if comp and hasattr(comp, "officers"):
                df = comp.officers()
                if isinstance(df, pd.DataFrame) and not df.empty:
                    # giữ đúng các cột cần thiết
                    keep = [
                        "officer_name", "officer_position", "position_short_name",
                        "update_date", "officer_own_percent", "quantity", "type"
                    ]
                    df = df.loc[:, [c for c in keep if c in df.columns]].copy()
                    if "quantity" in df:
                        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
                    if "officer_own_percent" in df:
                        df["officer_own_percent"] = pd.to_numeric(df["officer_own_percent"], errors="coerce")
                    # lọc những người "đang làm việc"
                    if "type" in df.columns:
                        df = df[df["type"].str.contains("đang", case=False, na=False)]
                    return df.reset_index().rename(columns={"index":"d"})
        except Exception:
            pass
        return pd.DataFrame(columns=[
            "d","officer_name","officer_position","position_short_name",
            "update_date","officer_own_percent","quantity","type"
        ])
    def company_subsidiaries(self, ticker: str) -> pd.DataFrame:
        """
        Lấy danh sách công ty con / liên kết từ VnStock (ưu tiên source='VCI'),
        chuẩn hoá về các cột:
            id, sub_organ_code, ownership_percent, organ_name, type

        type:
            - 'công ty con'      nếu ownership_percent >= 0.5
            - 'công ty liên kết' nếu ownership_percent < 0.5 hoặc None
        """
        t = (ticker or "").upper().strip()
        if not t:
            return pd.DataFrame(columns=["id","sub_organ_code","ownership_percent","organ_name","type"])

        try:
            stock = Vnstock().stock(symbol=t, source="VCI")
            comp = getattr(stock, "company", None)
            if not comp:
                return pd.DataFrame(columns=["id","sub_organ_code","ownership_percent","organ_name","type"])

            # Theo docs mới, thường là company.subsidiaries()
            candidates = []
            for m in ("subsidiaries", "ownerships", "relations", "affiliates"):
                if hasattr(comp, m):
                    try:
                        df = getattr(comp, m)()
                        if isinstance(df, pd.DataFrame) and not df.empty:
                            candidates.append(df)
                    except Exception:
                        pass

            if not candidates:
                return pd.DataFrame(columns=["id","sub_organ_code","ownership_percent","organ_name","type"])

            raw = pd.concat(candidates, ignore_index=True).drop_duplicates()
            cols = {c.lower(): c for c in raw.columns}

            def pick(*names):
                for n in names:
                    if n in raw.columns:
                        return n
                    ln = n.lower()
                    if ln in cols:
                        return cols[ln]
                return None

            id_col   = pick("id","org_id","company_id")
            code_col = pick("sub_organ_code","org_code","code","symbol","ticker","short_name")
            own_col  = pick("ownership_percent","own_percent","ratio","percent","ownership_rate")
            name_col = pick("organ_name","org_name","company_name","name","org_name_vi","org_fullname","org_full_name")

            out = pd.DataFrame({
                "id":   raw[id_col]   if id_col   else None,
                "sub_organ_code": raw[code_col] if code_col else None,
                "ownership_percent": pd.to_numeric(raw[own_col], errors="coerce") if own_col else None,
                "organ_name": raw[name_col] if name_col else None,
            }).copy()

            # Chuẩn hoá type dựa trên ownership_percent
            def infer_type(v):
                try:
                    if v is not None and float(v) >= 0.5:
                        return "công ty con"
                    else:
                        return "công ty liên kết"
                except Exception:
                    return "công ty liên kết"

            out["type"] = out["ownership_percent"].map(infer_type)

            # Sắp xếp: công ty con trước, rồi theo ownership_percent giảm dần
            if out["ownership_percent"].notna().any():
                out = out.sort_values(
                    by=["type","ownership_percent"],
                    ascending=[False, False]
                )
            else:
                out = out.sort_values(by=["type"], ascending=False)

            return out.reset_index(drop=True)[
                ["id","sub_organ_code","ownership_percent","organ_name","type"]
            ]
        except Exception:
            return pd.DataFrame(columns=["id","sub_organ_code","ownership_percent","organ_name","type"])
