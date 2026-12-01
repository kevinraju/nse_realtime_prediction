import os
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from upstox_data import fetch_historical_1m

load_dotenv()

instrument = os.getenv("INSTRUMENT_KEY", "NSE_EQ|INE002A01018")
# V3 minute candles are available from Jan 2022; API permits month-sized
# requests. Start with recent months, then extend the period if needed.
end = date.today() - timedelta(days=1)
start = end - timedelta(days=180)

df = fetch_historical_1m(instrument, start, end)
Path("data").mkdir(exist_ok=True)
out = "data/nse_1m_candles.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df):,} candles to {out}")
print(df.tail(3).to_string(index=False))
