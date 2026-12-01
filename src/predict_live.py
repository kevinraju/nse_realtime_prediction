
from pathlib import Path

import joblib
import pandas as pd

from relative_features import add_relative_features


DATA_PATH = Path("data/RELIANCE_1m.csv.gz")
MODEL_PATH = Path(
    "sagemaker_test_output/nse_direction_relative_3class.joblib"
)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("Loading Kaggle RELIANCE dataset...")
    candles = pd.read_csv(DATA_PATH, compression="gzip")

    # Match the original training-data preparation.
    candles = candles.rename(columns={
        "time": "timestamp",
        "Volume": "volume",
    })

    candles["timestamp"] = pd.to_datetime(
        candles["timestamp"], unit="s"
    )

    candles = (
        candles.sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    print("Generating relative-price features...")
    featured = add_relative_features(candles)

    bundle = joblib.load(MODEL_PATH)

    feature_columns = bundle["feature_columns"]
    model = bundle["model"]
    class_names = bundle["class_names"]

    featured = featured.dropna(subset=feature_columns)

    if featured.empty:
        raise RuntimeError("No valid feature rows were generated.")

    latest = featured.iloc[[-1]]
    X = latest[feature_columns]

    predicted_class = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]

    probability_map = {
        int(class_id): float(probability)
        for class_id, probability in zip(model.classes_, probabilities)
    }

    print("\n" + "=" * 55)
    print("RELIANCE DIRECTION PREDICTION")
    print("=" * 55)

    print("Data source:         Kaggle historical dataset")
    print("Last candle:         ", latest.iloc[0]["timestamp"])
    print("Last close:          ", round(float(latest.iloc[0]["close"]), 2))
    print("Prediction horizon:  ", bundle["horizon_minutes"], "minutes")
    print("Predicted direction: ", class_names[predicted_class])
    print(
        "Prediction confidence:",
        f"{probability_map[predicted_class]:.1%}"
    )

    print("\nClass probabilities:")

    for class_id in sorted(probability_map):
        print(
            f"{class_names[class_id]:10}: "
            f"{probability_map[class_id]:.1%}"
        )

    print("=" * 55)
    print("Historical-data prediction; not a live market signal.")
    print("=" * 55)


if __name__ == "__main__":
    main()
