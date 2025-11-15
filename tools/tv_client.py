# tools/tv_client.py
from __future__ import annotations
from tvDatafeed import TvDatafeed, Interval
import pandas as pd
import datetime as dt
import os


class TvClient:
    """
    Client nhỏ dùng TradingView (tvDatafeed) để lấy dữ liệu intraday 1m.
    Trả về DataFrame: date (datetime), open, high, low, close, volume
    """

    def __init__(self, username: str | None = None, password: str | None = None):
        # Ưu tiên lấy từ tham số, nếu không thì từ biến môi trường
        if username is None:
            username = os.getenv("TV_USERNAME")
        if password is None:
            password = os.getenv("TV_PASSWORD")

        if username and password:
            # login đầy đủ
            self.tv = TvDatafeed(username=username, password=password)
        else:
            # nologin: có thể bị giới hạn nhưng vẫn dùng được khá nhiều mã
            self.tv = TvDatafeed()

    def fetch_1m(self, symbol: str, exchange: str = "HOSE", since_days: int = 7) -> pd.DataFrame:
        """
        Lấy OHLCV 1 phút trong khoảng ~since_days gần nhất từ TradingView.

        - symbol: mã cổ phiếu, ví dụ 'TCB', 'FPT'
        - exchange: 'HOSE', 'HNX', 'UPCOM', ... (tạm default 'HOSE')
        - since_days: số ngày gần nhất cần lấy

        Trả về DataFrame với các cột:
            date (datetime), open, high, low, close, volume
        """
        # Ước lượng số nến: 1 ngày ~ 400 nến 1m
        n_bars = max(1, since_days * 400)

        df = self.tv.get_hist(
            symbol=symbol,
            exchange=exchange,
            interval=Interval.in_1_minute,
            n_bars=n_bars
        )

        if df is None or df.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        df = df.copy()

        # Index của tvDatafeed là datetime → đưa thành cột 'date'
        df = df.reset_index().rename(columns={"datetime": "date"})

        # Ép kiểu datetime & bỏ timezone nếu có
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        try:
            if getattr(df["date"].dt, "tz", None) is not None:
                df["date"] = df["date"].dt.tz_localize(None)
        except Exception:
            # nếu tz-naive thì tz_localize(None) sẽ báo lỗi, bỏ qua
            pass

        # Giữ đúng các cột chính
        keep = ["date", "open", "high", "low", "close", "volume"]
        df = df.loc[:, [c for c in keep if c in df.columns]].copy()

        # Ép kiểu số & lọc giá hợp lệ
        for c in ["open", "high", "low", "close", "volume"]:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
        return df
