import os
from datetime import date, timedelta
from urllib.parse import quote

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.upstox.com/v3"


def _headers():
    token = os.getenv("UPSTOX_ACCESS_TOKEN")
    if not token or token == "PASTE_YOUR_ACCESS_TOKEN_HERE":
        raise RuntimeError(
            "Set UPSTOX_ACCESS_TOKEN in your .env file. "
            "Do not share or commit this token."
        )
    return {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }


def _parse_candles(payload):
    if payload.get("status") != "success":
        raise RuntimeError(f"Upstox API returned: {payload}")
    rows = payload.get("data", {}).get("candles", [])
    if not rows:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )

    # Upstox candle order: timestamp, open, high, low, close, volume, OI.
    df = pd.DataFrame(
        rows,
        columns=["timestamp", "open", "high", "low", "close", "volume", "oi"][:len(rows[0])]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(
        "Asia/Kolkata"
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def fetch_historical_1m(instrument_key: str, start: date, end: date) -> pd.DataFrame:
    """Download 1-minute candles in month-sized requests (V3 API limit)."""
    if start > end:
        raise ValueError("start date must be on or before end date")

    encoded_key = quote(instrument_key, safe="")
    all_frames = []
    cursor = start

    while cursor <= end:
        # Keep each request inside one calendar month.
        if cursor.month == 12:
            month_end = date(cursor.year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = date(cursor.year, cursor.month + 1, 1) - timedelta(days=1)
        chunk_end = min(month_end, end)

        url = (
            f"{BASE_URL}/historical-candle/{encoded_key}/minutes/1/"
            f"{chunk_end.isoformat()}/{cursor.isoformat()}"
        )
        response = requests.get(url, headers=_headers(), timeout=30)
        response.raise_for_status()
        frame = _parse_candles(response.json())
        if not frame.empty:
            all_frames.append(frame)

        cursor = chunk_end + timedelta(days=1)

    if not all_frames:
        raise RuntimeError("No historical candles returned for the selected dates.")

    result = pd.concat(all_frames, ignore_index=True)
    return (
        result.drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def fetch_intraday_1m(instrument_key: str) -> pd.DataFrame:
    encoded_key = quote(instrument_key, safe="")
    url = f"{BASE_URL}/historical-candle/intraday/{encoded_key}/minutes/1"
    response = requests.get(url, headers=_headers(), timeout=20)
    response.raise_for_status()
    frame = _parse_candles(response.json())
    return frame.sort_values("timestamp").reset_index(drop=True)
