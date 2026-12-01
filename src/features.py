import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "return_1", "return_3", "return_5",
    "ema_5_gap", "ema_10_gap", "ema_20_gap",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "volatility_5", "volatility_15",
    "volume_change", "volume_ratio_20", "range_pct",
]


def add_features(candles: pd.DataFrame) -> pd.DataFrame:
    df = candles.copy().sort_values("timestamp").reset_index(drop=True)

    close = df["close"]
    df["return_1"] = close.pct_change(1)
    df["return_3"] = close.pct_change(3)
    df["return_5"] = close.pct_change(5)

    for span in (5, 10, 20):
        ema = close.ewm(span=span, adjust=False).mean()
        df[f"ema_{span}_gap"] = close / ema - 1.0

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = losses.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["volatility_5"] = df["return_1"].rolling(5).std()
    df["volatility_15"] = df["return_1"].rolling(15).std()
    df["volume_change"] = df["volume"].pct_change()
    mean_volume = df["volume"].rolling(20).mean()
    df["volume_ratio_20"] = df["volume"] / mean_volume.replace(0, np.nan)
    df["range_pct"] = (df["high"] - df["low"]) / close.replace(0, np.nan)

    return df.replace([np.inf, -np.inf], np.nan)


def make_training_frame(candles: pd.DataFrame, horizon_minutes: int = 5):
    df = add_features(candles)
    future_close = df["close"].shift(-horizon_minutes)
    future_time = df["timestamp"].shift(-horizon_minutes)

    # Exclude rows where missing/no-trade candles mean the target is not
    # exactly five clock minutes after the feature timestamp.
    exact_horizon = (
        future_time - df["timestamp"]
    ) == pd.Timedelta(minutes=horizon_minutes)

    df["target_up"] = (future_close > df["close"]).astype("float")
    df.loc[~exact_horizon, "target_up"] = np.nan
    df.loc[future_close.isna(), "target_up"] = np.nan

    return df.dropna(subset=FEATURE_COLUMNS + ["target_up"]).copy()
