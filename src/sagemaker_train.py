
import os
from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


# ==================================================
# SAGEMAKER DIRECTORIES
# ==================================================

DATA_DIR = Path(
    os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
)

MODEL_DIR = Path(
    os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
)

DATA_PATH = DATA_DIR / "reliance_features_relative.csv"
MODEL_PATH = MODEL_DIR / "nse_direction_relative_3class.joblib"


# ==================================================
# FEATURES AND TARGET
# ==================================================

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

CLASS_NAMES = ["DOWN", "NEUTRAL", "UP"]

HORIZON_SECONDS = 300

EXPECTED_CLASSES = [0, 1, 2]


# ==================================================
# LOAD DATA
# ==================================================

print("Loading relative-feature RELIANCE dataset from:")
print(DATA_PATH)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

dataset = pd.read_csv(DATA_PATH)

required_columns = ["time", "target"] + FEATURE_COLUMNS

missing = [
    column
    for column in required_columns
    if column not in dataset.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

# The time column contains Unix timestamps in seconds.
dataset["time"] = pd.to_numeric(
    dataset["time"],
    errors="raise",
)

dataset = dataset.sort_values(
    "time"
).reset_index(drop=True)

if dataset["time"].isna().any():
    raise ValueError("Timestamp column contains missing values.")

X = dataset[FEATURE_COLUMNS]
y = dataset["target"].astype(int)
timestamps = dataset["time"].astype("int64")

if sorted(y.unique().tolist()) != EXPECTED_CLASSES:
    raise ValueError(
        "Expected target labels: "
        "0=DOWN, 1=NEUTRAL, 2=UP."
    )

if X.isnull().any().any():
    raise ValueError(
        "Feature dataset contains missing values."
    )

print(f"\nTotal records: {len(dataset):,}")

print("\nClass distribution:")
print(
    y.value_counts()
    .sort_index()
    .rename(index={
        0: "DOWN",
        1: "NEUTRAL",
        2: "UP",
    })
)


# ==================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ==================================================

split = int(len(dataset) * 0.8)

test_start_time = timestamps.iloc[split]

X_test = X.iloc[split:]
y_test = y.iloc[split:]

# Five-minute purge to avoid target-horizon overlap.
train_mask = (
    timestamps.iloc[:split] + HORIZON_SECONDS
) < test_start_time

X_train = X.iloc[:split].loc[train_mask]
y_train = y.iloc[:split].loc[train_mask]

if len(X_train) == 0 or len(X_test) == 0:
    raise RuntimeError(
        "Not enough data after chronological split."
    )

if sorted(y_train.unique().tolist()) != EXPECTED_CLASSES:
    raise ValueError(
        "Training data is missing one or more target classes."
    )

if sorted(y_test.unique().tolist()) != EXPECTED_CLASSES:
    raise ValueError(
        "Test data is missing one or more target classes."
    )

print(f"\nTraining records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")


# ==================================================
# RANDOM FOREST MODEL
# ==================================================

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=8,
    min_samples_leaf=15,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

print("\nTraining three-class Random Forest...")
model.fit(X_train, y_train)


# ==================================================
# MODEL EVALUATION
# ==================================================

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions,
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions,
)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions,
)

baseline_balanced_accuracy = balanced_accuracy_score(
    y_test,
    baseline_predictions,
)

macro_auc = roc_auc_score(
    y_test,
    probabilities,
    labels=model.classes_,
    multi_class="ovr",
    average="macro",
)


# ==================================================
# PRINT RESULTS
# ==================================================

print("\n========== SAGEMAKER MODEL RESULTS ==========")

print(f"Accuracy: {accuracy:.4f}")

print(
    f"Balanced accuracy: {balanced_accuracy:.4f}"
)

print(
    f"Baseline accuracy: {baseline_accuracy:.4f}"
)

print(
    f"Baseline balanced accuracy: "
    f"{baseline_balanced_accuracy:.4f}"
)

print(f"Macro ROC AUC: {macro_auc:.4f}")

print("\nConfusion matrix:")
print("Rows = Actual, Columns = Predicted")
print("Class order: DOWN, NEUTRAL, UP")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=EXPECTED_CLASSES,
    )
)

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=EXPECTED_CLASSES,
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)


# ==================================================
# SAVE MODEL BUNDLE
# ==================================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

bundle = {
    "model": model,
    "feature_columns": FEATURE_COLUMNS,
    "class_names": {
        0: "DOWN",
        1: "NEUTRAL",
        2: "UP",
    },
    "horizon_minutes": 5,
    "symbol": "RELIANCE",
    "target_definition": (
        "DOWN if the five-minute future return is below -5 bps; "
        "NEUTRAL if it is within -5 to +5 bps; "
        "UP if it is above +5 bps."
    ),
    "model_configuration": {
        "n_estimators": 500,
        "max_depth": 8,
        "min_samples_leaf": 15,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": 42,
    },
}

joblib.dump(
    bundle,
    MODEL_PATH,
)

print(f"\nModel saved to: {MODEL_PATH}")

print("\n========== TRAINING COMPLETE ==========")
