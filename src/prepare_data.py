
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("data/RELIANCE_1m.csv.gz")
OUTPUT = Path("data/reliance_features_relative.csv")

print("Loading RELIANCE dataset...")
df = pd.read_csv(INPUT, compression="gzip")

# Clean and sort the data.
df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

# Identify continuous one-minute segments.
# Indicators reset after market closures and missing minutes.
df["segment"] = (df["time"].diff() != 60).cumsum()

print("Creating relative-price features...")

groups = df.groupby("segment", sort=False)

# Previous close within the same continuous segment.
previous_close = groups["close"].shift(1)

# Returns.
df["return_1m"] = groups["close"].pct_change(1)
df["return_5m"] = groups["close"].pct_change(5)
df["return_10m"] = groups["close"].pct_change(10)

# Opening gap relative to previous one-minute close.
df["open_gap"] = (
    (df["open"] - previous_close) / previous_close
)

# Exponential moving average gap.
df["ema_5"] = groups["close"].transform(
    lambda s: s.ewm(span=5, adjust=False).mean()
)

df["ema_20"] = groups["close"].transform(
    lambda s: s.ewm(span=20, adjust=False).mean()
)

df["ema_gap"] = (
    (df["ema_5"] - df["ema_20"]) / df["close"]
)

# RSI.
delta = groups["close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.groupby(df["segment"]).transform(
    lambda s: s.rolling(14).mean()
)

avg_loss = loss.groupby(df["segment"]).transform(
    lambda s: s.rolling(14).mean()
)

rs = avg_gain / avg_loss.replace(0, np.nan)
df["rsi_14"] = 100 - (100 / (1 + rs))

# Handle periods with gains but no losses.
df.loc[(avg_loss == 0) & (avg_gain > 0), "rsi_14"] = 100

# Handle periods with neither gains nor losses.
df.loc[(avg_loss == 0) & (avg_gain == 0), "rsi_14"] = 50

# Volatility.
df["volatility_5"] = groups["return_1m"].transform(
    lambda s: s.rolling(5).std()
)

# Relative volume instead of raw volume.
mean_volume = groups["Volume"].transform(
    lambda s: s.rolling(20).mean()
)

df["volume_ratio"] = (
    df["Volume"] / mean_volume.replace(0, np.nan)
)

# Candle structure.
df["candle_body"] = (
    (df["close"] - df["open"]) / df["open"]
)

df["upper_wick"] = (
    (df["high"] - df[["open", "close"]].max(axis=1))
    / df["open"]
)

df["lower_wick"] = (
    (df[["open", "close"]].min(axis=1) - df["low"])
    / df["open"]
)

df["candle_range"] = (
    (df["high"] - df["low"]) / df["close"]
)

# Closing position within the candle.
candle_height = df["high"] - df["low"]

df["close_position"] = (
    (df["close"] - df["low"])
    / candle_height.replace(0, np.nan)
)

# If the candle has no range, use the midpoint.
df.loc[candle_height == 0, "close_position"] = 0.5

# Five-minute future target.
close_by_time = df.set_index("time")["close"]
segment_by_time = df.set_index("time")["segment"]

future_time = df["time"] + 300

df["future_close"] = future_time.map(close_by_time)
df["future_segment"] = future_time.map(segment_by_time)

valid_future = (
    df["future_close"].notna()
    & (df["future_segment"] == df["segment"])
)

movement_bps = (
    (df["future_close"] - df["close"])
    / df["close"]
) * 10000

# Target labels:
# 0 = DOWN
# 1 = NEUTRAL
# 2 = UP
THRESHOLD_BPS = 5

df["target"] = np.nan

df.loc[valid_future, "target"] = np.select(
    [
        movement_bps[valid_future] < -THRESHOLD_BPS,
        movement_bps[valid_future] > THRESHOLD_BPS,
    ],
    [0, 2],
    default=1,
)

# New relative-price feature list.
FEATURE_COLUMNS = [
    "return_1m",
    "return_5m",
    "return_10m",
    "open_gap",
    "ema_gap",
    "rsi_14",
    "volatility_5",
    "volume_ratio",
    "candle_range",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "close_position",
]

# Remove incomplete or invalid observations.
df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=FEATURE_COLUMNS + ["target"]
).copy()

df["target"] = df["target"].astype(int)

# Save a separate experimental dataset.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df[["time"] + FEATURE_COLUMNS + ["target"]].to_csv(
    OUTPUT,
    index=False,
)

print("\nRelative-feature preparation completed!")
print("Prepared rows:", len(df))
print("Number of features:", len(FEATURE_COLUMNS))
print("DOWN labels:", int((df["target"] == 0).sum()))
print("NEUTRAL labels:", int((df["target"] == 1).sum()))
print("UP labels:", int((df["target"] == 2).sum()))
print("Threshold:", THRESHOLD_BPS, "basis points")
print("Features:", FEATURE_COLUMNS)
print("Output:", OUTPUT)
