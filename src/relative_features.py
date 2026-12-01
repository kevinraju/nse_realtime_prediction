
import numpy as np
import pandas as pd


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


def add_relative_features(candles: pd.DataFrame) -> pd.DataFrame:
    required = [
        "timestamp", "open", "high",
        "low", "close", "volume"
    ]

    missing = [col for col in required if col not in candles.columns]
    if missing:
        raise ValueError(f"Missing candle columns: {missing}")

    df = candles.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = (
        df.sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    # Reset indicators whenever consecutive candles are not
    # exactly one minute apart.
    df["segment"] = (
        df["timestamp"].diff() != pd.Timedelta(minutes=1)
    ).cumsum()

    groups = df.groupby("segment", sort=False)

    # Previous close within the same continuous segment.
    previous_close = groups["close"].shift(1)

    # Returns.
    df["return_1m"] = groups["close"].pct_change(1)
    df["return_5m"] = groups["close"].pct_change(5)
    df["return_10m"] = groups["close"].pct_change(10)

    # Opening gap.
    df["open_gap"] = (
        (df["open"] - previous_close) / previous_close
    )

    # Exponential moving averages.
    df["ema_5"] = groups["close"].transform(
        lambda s: s.ewm(span=5, adjust=False).mean()
    )

    df["ema_20"] = groups["close"].transform(
        lambda s: s.ewm(span=20, adjust=False).mean()
    )

    df["ema_gap"] = (
        (df["ema_5"] - df["ema_20"]) / df["close"]
    )

    # RSI: same rolling calculation as training.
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

    df.loc[
        (avg_loss == 0) & (avg_gain > 0), "rsi_14"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0), "rsi_14"
    ] = 50

    # Volatility.
    df["volatility_5"] = groups["return_1m"].transform(
        lambda s: s.rolling(5).std()
    )

    # Relative volume.
    mean_volume = groups["volume"].transform(
        lambda s: s.rolling(20).mean()
    )

    df["volume_ratio"] = (
        df["volume"] / mean_volume.replace(0, np.nan)
    )

    # Candle structure.
    df["candle_body"] = (
        (df["close"] - df["open"]) / df["open"]
    )

    df["upper_wick"] = (
        (
            df["high"]
            - df[["open", "close"]].max(axis=1)
        ) / df["open"]
    )

    df["lower_wick"] = (
        (
            df[["open", "close"]].min(axis=1)
            - df["low"]
        ) / df["open"]
    )

    df["candle_range"] = (
        (df["high"] - df["low"]) / df["close"]
    )

    candle_height = df["high"] - df["low"]

    df["close_position"] = (
        (df["close"] - df["low"])
        / candle_height.replace(0, np.nan)
    )

    df.loc[
        candle_height == 0, "close_position"
    ] = 0.5

    return df.replace([np.inf, -np.inf], np.nan)
