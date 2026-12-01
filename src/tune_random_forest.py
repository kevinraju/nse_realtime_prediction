
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("data/reliance_features_relative.csv")

ALL_FEATURES = [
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

TOP_5_FEATURES = [
    "candle_range",
    "volatility_5",
    "ema_gap",
    "return_5m",
    "close_position",
]

FEATURE_SETS = {
    "Top 5": TOP_5_FEATURES,
    "All 13": ALL_FEATURES,
}

HORIZON_SECONDS = 300
N_SPLITS = 3

# Only the first 80% is used for tuning.
DEV_RATIO = 0.80


# ==========================================
# HYPERPARAMETER CONFIGURATIONS
# ==========================================

CONFIGURATIONS = [
    {
        "name": "Original",
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_leaf": 15,
        "max_features": "sqrt",
    },
    {
        "name": "Shallower trees",
        "n_estimators": 300,
        "max_depth": 6,
        "min_samples_leaf": 15,
        "max_features": "sqrt",
    },
    {
        "name": "Deeper trees",
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 15,
        "max_features": "sqrt",
    },
    {
        "name": "Smaller leaves",
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_leaf": 10,
        "max_features": "sqrt",
    },
    {
        "name": "Larger leaves",
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_leaf": 30,
        "max_features": "sqrt",
    },
    {
        "name": "More trees",
        "n_estimators": 500,
        "max_depth": 8,
        "min_samples_leaf": 15,
        "max_features": "sqrt",
    },
    {
        "name": "More features per split",
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_leaf": 15,
        "max_features": 0.8,
    },
]


def create_model(config):
    return RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        max_features=config["max_features"],
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def calculate_metrics(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    aligned_probabilities = np.zeros(
        (len(X_test), 3)
    )

    for column, class_id in enumerate(model.classes_):
        aligned_probabilities[:, class_id] = (
            probabilities[:, column]
        )

    return {
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test,
            predictions,
        ),
        "macro_auc": roc_auc_score(
            y_test,
            aligned_probabilities,
            labels=[0, 1, 2],
            multi_class="ovr",
            average="macro",
        ),
    }


# ==========================================
# LOAD DATA
# ==========================================

print("Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

df = pd.read_csv(DATA_PATH)

df = df.sort_values("time").reset_index(drop=True)

required_columns = ALL_FEATURES + ["time", "target"]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

X = df[ALL_FEATURES]

y = df["target"].astype(int)

timestamps = df["time"].astype("int64")

if X.isnull().any().any():
    raise ValueError(
        "Missing feature values found."
    )

if sorted(y.unique().tolist()) != [0, 1, 2]:
    raise ValueError(
        "Expected DOWN=0, NEUTRAL=1, UP=2."
    )

print(f"Total records: {len(df):,}")


# ==========================================
# SEPARATE DEVELOPMENT AND LATEST DATA
# ==========================================

dev_end = int(len(df) * DEV_RATIO)

X_dev = X.iloc[:dev_end]
y_dev = y.iloc[:dev_end]
time_dev = timestamps.iloc[:dev_end]

print(f"Development records: {len(X_dev):,}")
print(f"Latest exploratory segment: {len(df) - dev_end:,}")


# ==========================================
# CHRONOLOGICAL VALIDATION FOLDS
# ==========================================

initial_train_end = len(X_dev) // (N_SPLITS + 1)

test_size = (
    len(X_dev) - initial_train_end
) // N_SPLITS

folds = []

for fold in range(N_SPLITS):

    train_end = (
        initial_train_end + fold * test_size
    )

    test_start = train_end

    test_end = min(
        test_start + test_size,
        len(X_dev),
    )

    test_start_time = time_dev.iloc[test_start]

    # Purge training rows whose five-minute target
    # could overlap the validation period.
    train_mask = (
        time_dev.iloc[:train_end] + HORIZON_SECONDS
    ) < test_start_time

    X_train = X_dev.iloc[:train_end].loc[train_mask]
    y_train = y_dev.iloc[:train_end].loc[train_mask]

    X_validation = X_dev.iloc[test_start:test_end]
    y_validation = y_dev.iloc[test_start:test_end]

    if sorted(y_train.unique().tolist()) != [0, 1, 2]:
        raise ValueError(
            f"Fold {fold + 1} is missing a training class."
        )

    folds.append(
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
        )
    )


# ==========================================
# HYPERPARAMETER TUNING
# ==========================================

results = []

total_runs = (
    len(FEATURE_SETS)
    * len(CONFIGURATIONS)
    * N_SPLITS
)

run_number = 0

print("\n" + "=" * 70)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 70)

print(f"Feature sets: {len(FEATURE_SETS)}")
print(f"Configurations: {len(CONFIGURATIONS)}")
print(f"Validation folds: {N_SPLITS}")
print(f"Total model fits: {total_runs}")


for feature_name, selected_features in FEATURE_SETS.items():

    for config in CONFIGURATIONS:

        fold_metrics = []

        print(
            f"\nTesting {feature_name} | "
            f"{config['name']}"
        )

        for fold_number, fold_data in enumerate(
            folds,
            start=1,
        ):

            X_train, y_train, X_val, y_val = fold_data

            model = create_model(config)

            model.fit(
                X_train[selected_features],
                y_train,
            )

            metrics = calculate_metrics(
                model,
                X_val[selected_features],
                y_val,
            )

            fold_metrics.append(metrics)

            run_number += 1

            print(
                f"  Fold {fold_number}: "
                f"Balanced Accuracy = "
                f"{metrics['balanced_accuracy']:.4f}, "
                f"Macro AUC = {metrics['macro_auc']:.4f}"
            )

            print(
                f"  Progress: {run_number}/{total_runs}"
            )

        results.append({
            "Feature Set": feature_name,
            "Configuration": config["name"],
            "Feature Count": len(selected_features),
            "Trees": config["n_estimators"],
            "Max Depth": config["max_depth"],
            "Min Leaf": config["min_samples_leaf"],
            "Max Features": config["max_features"],
            "Mean Accuracy": np.mean([
                m["accuracy"] for m in fold_metrics
            ]),
            "Mean Balanced Accuracy": np.mean([
                m["balanced_accuracy"] for m in fold_metrics
            ]),
            "Mean Macro AUC": np.mean([
                m["macro_auc"] for m in fold_metrics
            ]),
        })


# ==========================================
# RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=[
        "Mean Balanced Accuracy",
        "Mean Macro AUC",
    ],
    ascending=False,
).reset_index(drop=True)

print("\n" + "=" * 90)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 90)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Mean Accuracy": "{:.4f}".format,
            "Mean Balanced Accuracy": "{:.4f}".format,
            "Mean Macro AUC": "{:.4f}".format,
        },
    )
)

best_result = results_df.iloc[0]

print("\n" + "=" * 70)
print("BEST CONFIGURATION")
print("=" * 70)

print(best_result.to_string())


# ==========================================
# EXPLORATORY CHECK ON LATEST DATA
# ==========================================

print("\n" + "=" * 70)
print("EXPLORATORY CHECK ON LATEST DATA")
print("=" * 70)

print(
    "Note: This segment was already examined during "
    "the previous feature-ablation experiment."
)

best_feature_name = best_result["Feature Set"]

best_features = FEATURE_SETS[best_feature_name]

best_config = next(
    config
    for config in CONFIGURATIONS
    if config["name"] == best_result["Configuration"]
)

latest_start_time = timestamps.iloc[dev_end]

train_mask = (
    timestamps.iloc[:dev_end] + HORIZON_SECONDS
) < latest_start_time

X_final_train = X.iloc[:dev_end].loc[train_mask]
y_final_train = y.iloc[:dev_end].loc[train_mask]

X_latest = X.iloc[dev_end:]
y_latest = y.iloc[dev_end:]

final_model = create_model(best_config)

final_model.fit(
    X_final_train[best_features],
    y_final_train,
)

latest_metrics = calculate_metrics(
    final_model,
    X_latest[best_features],
    y_latest,
)

print(f"\nSelected feature set: {best_feature_name}")
print(f"Selected configuration: {best_config['name']}")

print(
    f"Latest accuracy: "
    f"{latest_metrics['accuracy']:.4f}"
)

print(
    f"Latest balanced accuracy: "
    f"{latest_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Latest macro AUC: "
    f"{latest_metrics['macro_auc']:.4f}"
)

print(
    "\nNo model file has been overwritten or saved."
)

print("\n========== TUNING COMPLETE ==========")
