
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("data/reliance_features_relative.csv")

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
N_SPLITS = 4

IMPORTANCE_REPEATS = 3

CLASS_NAMES = {
    0: "DOWN",
    1: "NEUTRAL",
    2: "UP",
}


# ==========================================
# RANDOM FOREST
# ==========================================

def create_model():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


# ==========================================
# LOAD DATA
# ==========================================

print("Loading RELIANCE relative-feature dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

df = df.sort_values("time").reset_index(drop=True)

required_columns = FEATURE_COLUMNS + ["time", "target"]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

X = df[FEATURE_COLUMNS]

y = df["target"].astype(int)

timestamps = df["time"].astype("int64")

if sorted(y.unique().tolist()) != [0, 1, 2]:
    raise ValueError(
        "Expected classes 0=DOWN, 1=NEUTRAL, 2=UP."
    )

if X.isnull().any().any():
    raise ValueError(
        "Dataset contains missing feature values."
    )

print(f"Total records: {len(df):,}")


# ==========================================
# WALK-FORWARD SPLIT SETUP
# ==========================================

initial_train_end = len(df) // (N_SPLITS + 1)

test_size = (
    len(df) - initial_train_end
) // N_SPLITS


# ==========================================
# FEATURE SELECTION USING FOLDS 1-3
# ==========================================

print("\n" + "=" * 65)
print("FEATURE SELECTION USING VALIDATION FOLDS 1-3")
print("=" * 65)

importance_results = []

for fold in range(N_SPLITS - 1):

    print(f"\nProcessing validation fold {fold + 1}...")

    train_end = initial_train_end + fold * test_size

    test_start = train_end

    test_end = test_start + test_size

    test_start_time = timestamps.iloc[test_start]

    # Five-minute purge.
    train_mask = (
        timestamps.iloc[:train_end] + HORIZON_SECONDS
    ) < test_start_time

    X_train = X.iloc[:train_end].loc[train_mask]

    y_train = y.iloc[:train_end].loc[train_mask]

    X_validation = X.iloc[test_start:test_end]

    y_validation = y.iloc[test_start:test_end]

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")

    if sorted(y_train.unique().tolist()) != [0, 1, 2]:
        raise ValueError(
            f"Fold {fold + 1}: training data is missing a class."
        )

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    print("Calculating validation feature importance...")

    importance = permutation_importance(
        model,
        X_validation,
        y_validation,
        scoring="balanced_accuracy",
        n_repeats=IMPORTANCE_REPEATS,
        random_state=42,
        n_jobs=-1,
    )

    importance_results.append(
        importance.importances_mean
    )


# ==========================================
# AGGREGATE VALIDATION IMPORTANCE
# ==========================================

average_importance = np.mean(
    importance_results,
    axis=0,
)

importance_df = pd.DataFrame({
    "Feature": FEATURE_COLUMNS,
    "Mean Importance": average_importance,
})

importance_df = importance_df.sort_values(
    by="Mean Importance",
    ascending=False,
).reset_index(drop=True)

print("\n" + "=" * 65)
print("AVERAGE FEATURE IMPORTANCE - VALIDATION FOLDS 1-3")
print("=" * 65)

print(
    importance_df.to_string(
        index=False,
        formatters={
            "Mean Importance": "{:.6f}".format,
        },
    )
)


# ==========================================
# DEFINE FEATURE SUBSETS
# ==========================================

ranked_features = importance_df["Feature"].tolist()

feature_subsets = {
    "Top 5 features": ranked_features[:5],
    "Top 8 features": ranked_features[:8],
    "Top 10 features": ranked_features[:10],
    "All 13 features": FEATURE_COLUMNS,
}

print("\n" + "=" * 65)
print("FEATURE SUBSETS TO BE TESTED")
print("=" * 65)

for name, features in feature_subsets.items():

    print(f"\n{name}:")
    print(", ".join(features))


# ==========================================
# PREPARE FINAL HOLDOUT FOLD 4
# ==========================================

print("\n" + "=" * 65)
print("FINAL HOLDOUT EVALUATION - FOLD 4")
print("=" * 65)

fold = N_SPLITS - 1

train_end = initial_train_end + fold * test_size

test_start = train_end

test_end = len(df)

test_start_time = timestamps.iloc[test_start]

# Five-minute purge.
train_mask = (
    timestamps.iloc[:train_end] + HORIZON_SECONDS
) < test_start_time

X_train = X.iloc[:train_end].loc[train_mask]

y_train = y.iloc[:train_end].loc[train_mask]

X_test = X.iloc[test_start:test_end]

y_test = y.iloc[test_start:test_end]

print(f"Training rows: {len(X_train):,}")
print(f"Testing rows: {len(X_test):,}")

if sorted(y_train.unique().tolist()) != [0, 1, 2]:
    raise ValueError(
        "Final training data is missing a class."
    )


# ==========================================
# BASELINE
# ==========================================

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(
    X_train,
    y_train,
)

baseline_predictions = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions,
)

baseline_balanced_accuracy = balanced_accuracy_score(
    y_test,
    baseline_predictions,
)

print("\nMajority-class baseline:")

print(
    f"Accuracy: {baseline_accuracy:.4f}"
)

print(
    f"Balanced accuracy: {baseline_balanced_accuracy:.4f}"
)


# ==========================================
# TEST FEATURE SUBSETS
# ==========================================

ablation_results = []

for subset_name, selected_features in feature_subsets.items():

    print("\n" + "=" * 65)
    print(f"TESTING: {subset_name}")
    print("=" * 65)

    print(f"Number of features: {len(selected_features)}")

    model = create_model()

    model.fit(
        X_train[selected_features],
        y_train,
    )

    predictions = model.predict(
        X_test[selected_features]
    )

    probabilities = model.predict_proba(
        X_test[selected_features]
    )

    aligned_probabilities = np.zeros(
        (len(X_test), 3)
    )

    for column, class_id in enumerate(model.classes_):

        aligned_probabilities[:, class_id] = (
            probabilities[:, column]
        )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    auc = roc_auc_score(
        y_test,
        aligned_probabilities,
        labels=[0, 1, 2],
        multi_class="ovr",
        average="macro",
    )

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f}"
    )

    print(f"Macro ROC AUC: {auc:.4f}")

    print("\nConfusion matrix:")
    print("Rows = Actual, Columns = Predicted")
    print("Order: DOWN, NEUTRAL, UP")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2],
        )
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=[
                "DOWN",
                "NEUTRAL",
                "UP",
            ],
            digits=4,
            zero_division=0,
        )
    )

    ablation_results.append({
        "Model": subset_name,
        "Feature Count": len(selected_features),
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro ROC AUC": auc,
    })


# ==========================================
# FINAL ABLATION COMPARISON
# ==========================================

results_df = pd.DataFrame(ablation_results)

print("\n" + "=" * 75)
print("FINAL FEATURE ABLATION COMPARISON")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Balanced Accuracy": "{:.4f}".format,
            "Macro ROC AUC": "{:.4f}".format,
        },
    )
)

print("\nBaseline accuracy:", f"{baseline_accuracy:.4f}")

print(
    "Baseline balanced accuracy:",
    f"{baseline_balanced_accuracy:.4f}",
)

best_model = results_df.sort_values(
    by="Balanced Accuracy",
    ascending=False,
).iloc[0]

print("\nBest feature subset by balanced accuracy:")

print(best_model["Model"])

print(
    "Balanced accuracy:",
    f"{best_model['Balanced Accuracy']:.4f}",
)

print("\n========== FEATURE ABLATION COMPLETE ==========")
