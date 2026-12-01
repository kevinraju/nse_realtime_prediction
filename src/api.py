
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "nse_direction_relative_3class.joblib"
DATA_PATH = BASE_DIR / "data" / "reliance_features_relative.csv"

# Load the three-class model bundle
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
feature_columns = bundle["feature_columns"]
class_names = {
    int(key): value for key, value in bundle["class_names"].items()
}

HORIZON_MINUTES = bundle.get("horizon_minutes", 5)
SYMBOL = bundle.get("symbol", "RELIANCE")

app = FastAPI(
    title="NSE Stock Direction Prediction API",
    description="Experimental three-class, five-minute stock direction prediction API",
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(BASE_DIR / "static" / "index.html")

class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    return_1m: float
    return_5m: float
    return_10m: float
    open_gap: float
    ema_gap: float
    rsi_14: float
    volatility_5: float
    volume_ratio: float
    candle_range: float
    candle_body: float
    upper_wick: float
    lower_wick: float
    close_position: float


@app.get("/")
def home():
    return {
        "message": "NSE Stock Prediction API is running",
        "status": "OK",
        "model": "Random Forest - Three Class",
        "symbol": SYMBOL,
        "prediction_horizon_minutes": HORIZON_MINUTES,
        "classes": class_names,
        "data_mode": "Historical demonstration",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_type": "Three-class Random Forest",
    }


@app.get("/sample")
def get_sample():
    """Return the latest usable historical feature row."""

    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Relative-feature dataset not found",
        )

    df = pd.read_csv(DATA_PATH)

    missing_columns = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset is missing columns: {missing_columns}",
        )

    valid_rows = df.dropna(subset=feature_columns)

    if valid_rows.empty:
        raise HTTPException(
            status_code=404,
            detail="No valid feature rows found",
        )

    row = valid_rows.iloc[-1]

    return {
        "symbol": SYMBOL,
        "data_mode": "historical",
        "timestamp": str(row["time"]),
        "features": {
            column: float(row[column])
            for column in feature_columns
        },
    }


@app.get("/predict/latest")
def predict_latest():
    """Predict direction using the latest valid historical feature row."""

    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Relative-feature dataset not found",
        )

    df = pd.read_csv(DATA_PATH)

    valid_rows = df.dropna(subset=feature_columns)

    if valid_rows.empty:
        raise HTTPException(
            status_code=404,
            detail="No valid feature rows found",
        )

    row = valid_rows.iloc[-1]

    input_data = pd.DataFrame(
        [[float(row[column]) for column in feature_columns]],
        columns=feature_columns,
    )

    predicted_class = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    probability_map = {
        int(class_id): float(probability)
        for class_id, probability in zip(model.classes_, probabilities)
    }

    return {
        "symbol": SYMBOL,
        "timestamp": str(row["time"]),
        "prediction_horizon_minutes": HORIZON_MINUTES,
        "predicted_direction": class_names[predicted_class],
        "probability_down": probability_map.get(0, 0.0),
        "probability_neutral": probability_map.get(1, 0.0),
        "probability_up": probability_map.get(2, 0.0),
        "data_mode": "Prediction from latest historical Kaggle features",
        "warning": (
            "Experimental model. Probabilities are not calibrated "
            "and this is not financial advice."
        ),
    }


@app.get("/predict/at/{row_index}")
def predict_at_row(row_index: int):
    """Predict direction using a selected historical feature row."""

    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Relative-feature dataset not found",
        )

    df = pd.read_csv(DATA_PATH)

    valid_rows = df.dropna(subset=feature_columns).reset_index(drop=True)

    if valid_rows.empty:
        raise HTTPException(
            status_code=404,
            detail="No valid feature rows found",
        )

    if row_index < 0 or row_index >= len(valid_rows):
        raise HTTPException(
            status_code=400,
            detail=f"Row index must be between 0 and {len(valid_rows) - 1}",
        )

    row = valid_rows.iloc[row_index]

    input_data = pd.DataFrame(
        [[float(row[column]) for column in feature_columns]],
        columns=feature_columns,
    )

    predicted_class = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    probability_map = {
        int(class_id): float(probability)
        for class_id, probability in zip(model.classes_, probabilities)
    }

    return {
        "symbol": SYMBOL,
        "row_index": row_index,
        "timestamp": str(row["time"]),
        "prediction_horizon_minutes": HORIZON_MINUTES,
        "predicted_direction": class_names[predicted_class],
        "probability_down": probability_map.get(0, 0.0),
        "probability_neutral": probability_map.get(1, 0.0),
        "probability_up": probability_map.get(2, 0.0),
        "data_mode": "Prediction from selected historical Kaggle features",
        "warning": (
            "Experimental model. Probabilities are not calibrated "
            "and this is not financial advice."
        ),
    }

@app.post("/predict")
def predict(data: PredictionInput):

    input_data = pd.DataFrame(
        [[getattr(data, column) for column in feature_columns]],
        columns=feature_columns,
    )

    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    probability_by_class = {
        class_names[int(label)]: float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }

    return {
        "symbol": SYMBOL,
        "prediction_horizon_minutes": HORIZON_MINUTES,
        "predicted_direction": class_names[prediction],
        "probability_down": round(
            probability_by_class.get("DOWN", 0.0), 4
        ),
        "probability_neutral": round(
            probability_by_class.get("NEUTRAL", 0.0), 4
        ),
        "probability_up": round(
            probability_by_class.get("UP", 0.0), 4
        ),
        "data_mode": "Model prediction from supplied historical features",
        "warning": (
            "Experimental model. Probabilities are not calibrated "
            "and this is not financial advice."
        ),
    }



@app.get("/history/prices")
def get_history_prices(limit: int = 200, end_row: int | None = None):
    if limit < 1 or limit > 1000:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 1000"
        )

    # Read the original RELIANCE price dataset
    raw_data_path = BASE_DIR / "data" / "RELIANCE_1m.csv.gz"

    if not raw_data_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Original RELIANCE price dataset not found"
        )

    prices_df = pd.read_csv(
        raw_data_path,
        compression="gzip",
        usecols=["time", "open", "high", "low", "close", "Volume"]
    )

    prices_df["time"] = pd.to_numeric(
        prices_df["time"], errors="coerce"
    )
    prices_df = prices_df.dropna(
        subset=["time", "open", "high", "low", "close"]
    )

    # If a historical feature row was selected, use its timestamp
    # to locate the corresponding raw price candles.
    if end_row is not None:
        feature_times = pd.read_csv(
            DATA_PATH,
            usecols=["time"]
        )

        if end_row < 0 or end_row >= len(feature_times):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid historical row. Valid range: 0 to {len(feature_times) - 1}"
            )

        end_time = float(feature_times.iloc[end_row]["time"])

        prices_df = prices_df[
            prices_df["time"] <= end_time
        ]

    prices_df = prices_df.tail(limit)

    if prices_df.empty:
        raise HTTPException(
            status_code=404,
            detail="No price candles found for the requested row"
        )

    prices = []

    for _, row in prices_df.iterrows():
        prices.append({
            "time": int(row["time"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": int(row["Volume"])
        })

    return {
        "symbol": SYMBOL,
        "count": len(prices),
        "end_row": end_row,
        "prices": prices
    }
