import pandas as pd
import numpy as np

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()

# def rsi(series: pd.Series, window: int = 14) -> pd.Series:
#     delta = series.diff()
#     up = np.where(delta > 0, delta, 0.0)
#     down = np.where(delta < 0, -delta, 0.0)
#     roll_up = pd.Series(up, index=series.index).ewm(alpha=1/window, adjust=False).mean()
#     roll_down = pd.Series(down, index=series.index).ewm(alpha=1/window, adjust=False).mean()
#     rs = roll_up / (roll_down + 1e-12)
#     return 100 - (100 / (1 + rs))
def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    series = series.astype(float)

    delta = series.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)

    up_s = pd.Series(up, index=series.index)
    down_s = pd.Series(down, index=series.index)

    roll_up = up_s.ewm(alpha=1/window, adjust=False, min_periods=window).mean()
    roll_down = down_s.ewm(alpha=1/window, adjust=False, min_periods=window).mean()

    rs = roll_up / (roll_down + 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return rsi

