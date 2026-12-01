
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.dummy import DummyClassifier

# Configuration
DATA_PATH = Path("data/reliance_features_relative.csv")
MODEL_PATH = Path("models/nse_direction_relative_3class.joblib")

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
HORIZON_SECONDS = 300
CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = ["DOWN", "NEUTRAL", "UP"]

print("Loading prepared RELIANCE dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"{DATA_PATH} not found. Run python src/prepare_data.py first."
    )

dataset = pd.read_csv(DATA_PATH)

required_columns = ["time", "target"] + FEATURE_COLUMNS
missing = [c for c in required_columns if c not in dataset.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

dataset = dataset.sort_values("time").reset_index(drop=True)

X = dataset[FEATURE_COLUMNS]
y = dataset["target"].astype(int)
timestamps = dataset["time"].astype("int64")

if sorted(y.unique().tolist()) != CLASS_LABELS:
    raise ValueError(
        "Expected target labels 0=DOWN, 1=NEUTRAL, 2=UP."
    )

# Chronological 80/20 split
split = int(len(dataset) * 0.8)
test_start_time = timestamps.iloc[split]

X_test = X.iloc[split:]
y_test = y.iloc[split:]

# Purge training rows whose five-minute target reaches
# the beginning of the test period.
train_mask = (
    timestamps.iloc[:split] + HORIZON_SECONDS
) < test_start_time

X_train = X.iloc[:split].loc[train_mask]
y_train = y.iloc[:split].loc[train_mask]

if len(X_train) == 0 or len(X_test) == 0:
    raise RuntimeError("Not enough data after chronological split.")

print(f"Total records: {len(dataset):,}")
print(f"Training records after purge: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nTraining the three-class Random Forest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=15,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# Predictions and probabilities
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

# Majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_test)

print("\n========== THREE-CLASS MODEL RESULTS ==========")

print(f"Accuracy:          {accuracy_score(y_test, predictions):.4f}")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, predictions):.4f}"
)

print(
    f"Baseline accuracy: "
    f"{accuracy_score(y_test, baseline_predictions):.4f}"
)

print(
    f"Baseline balanced accuracy: "
    f"{balanced_accuracy_score(y_test, baseline_predictions):.4f}"
)

print("\nMulticlass ROC AUC:")
print(
    roc_auc_score(
        y_test,
        probabilities,
        labels=model.classes_,
        multi_class="ovr",
        average="macro",
    )
)

print("\nConfusion matrix (DOWN, NEUTRAL, UP):")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_LABELS,
    )
)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)

# Save the experimental model separately.
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

bundle = {
    "model": model,
    "feature_columns": FEATURE_COLUMNS,
    "horizon_minutes": 5,
    "symbol": "RELIANCE",
    "target_definition": (
        "DOWN below -5 bps, NEUTRAL within +/-5 bps, "
        "UP above +5 bps after exactly 5 minutes"
    ),
    "threshold_bps": 5,
    "class_labels": {
        0: "DOWN",
        1: "NEUTRAL",
        2: "UP",
    },
}

joblib.dump(bundle, MODEL_PATH)

print(f"\nThree-class model saved successfully: {MODEL_PATH}")
