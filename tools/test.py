from tvDatafeed import TvDatafeed, Interval
from tv_client import TvClient

tv = TvClient()
df = tv.fetch_1m("TCB", "HOSE", since_days=7)
print(df.head(100))
print(df.tail())
