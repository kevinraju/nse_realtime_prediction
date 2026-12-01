
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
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

CLASS_NAMES = {
    0: "DOWN",
    1: "NEUTRAL",
    2: "UP",
}


# ==========================================
# MODEL DEFINITIONS
# ==========================================

def create_models():

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=15,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=42,
            )),
        ]),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),
    }


# ==========================================
# LOAD DATA
# ==========================================

print("Loading relative-feature RELIANCE dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"{DATA_PATH} not found."
    )

df = pd.read_csv(DATA_PATH)
df = df.sort_values("time").reset_index(drop=True)

missing = [
    column
    for column in FEATURE_COLUMNS + ["time", "target"]
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

X = df[FEATURE_COLUMNS]
y = df["target"].astype(int)
timestamps = df["time"].astype("int64")

if sorted(y.unique().tolist()) != [0, 1, 2]:
    raise ValueError(
        "Expected labels 0=DOWN, 1=NEUTRAL, 2=UP."
    )

if X.isnull().any().any():
    raise ValueError("Feature dataset contains missing values.")

print(f"Total records: {len(df):,}")

print("\nClass distribution:")
print(y.value_counts().sort_index().rename(index=CLASS_NAMES))


# ==========================================
# WALK-FORWARD SETUP
# ==========================================

initial_train_end = len(df) // (N_SPLITS + 1)

test_size = (
    len(df) - initial_train_end
) // N_SPLITS

results = []
baseline_results = []


# ==========================================
# WALK-FORWARD TRAINING
# ==========================================

for fold in range(N_SPLITS):

    print("\n" + "=" * 60)
    print(f"FOLD {fold + 1}")
    print("=" * 60)

    train_end = initial_train_end + fold * test_size

    test_start = train_end

    test_end = (
        len(df)
        if fold == N_SPLITS - 1
        else test_start + test_size
    )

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
            f"Fold {fold + 1}: training data is missing a class."
        )

    # Majority-class baseline.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions,
    )

    baseline_balanced_accuracy = balanced_accuracy_score(
        y_test,
        baseline_predictions,
    )

    baseline_results.append({
        "Fold": fold + 1,
        "Accuracy": baseline_accuracy,
        "Balanced accuracy": baseline_balanced_accuracy,
    })

    print("\nBaseline:")
    print(f"Accuracy: {baseline_accuracy:.4f}")

    print(
        "Balanced accuracy:",
        f"{baseline_balanced_accuracy:.4f}",
    )

    # Train all three models on the same fold.
    models = create_models()

    for model_name, model in models.items():

        print("\n" + "-" * 50)
        print(f"Training: {model_name}")
        print("-" * 50)

        if model_name == "HistGradientBoosting":

            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train,
            )

            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weights,
            )

        else:

            model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # ==========================================
        # FINAL RANDOM FOREST HOLDOUT EVALUATION
        # ==========================================

        if model_name == "Random Forest" and fold == N_SPLITS - 1:

            print("\n" + "=" * 60)
            print("FINAL HOLDOUT FOLD - RANDOM FOREST")
            print("=" * 60)

            print("\nConfusion Matrix:")
            print("Rows = Actual, Columns = Predicted")
            print("Order: DOWN, NEUTRAL, UP")

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1, 2],
            )

            print(cm)

            print("\nClassification Report:")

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

            # ==========================================
            # PERMUTATION FEATURE IMPORTANCE
            # ==========================================

            print("\nCalculating permutation feature importance...")
            print("Metric: Balanced Accuracy")
            print("Repeats per feature: 5")

            importance = permutation_importance(
                model,
                X_test,
                y_test,
                scoring="balanced_accuracy",
                n_repeats=5,
                random_state=42,
                n_jobs=-1,
            )

            importance_df = pd.DataFrame({
                "Feature": FEATURE_COLUMNS,
                "Importance": importance.importances_mean,
                "Standard Deviation": importance.importances_std,
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False,
            )

            print("\n" + "=" * 60)
            print("RANDOM FOREST FEATURE IMPORTANCE")
            print("=" * 60)

            print(
                importance_df.to_string(
                    index=False,
                    formatters={
                        "Importance": "{:.6f}".format,
                        "Standard Deviation": "{:.6f}".format,
                    },
                )
            )

        # ==========================================
        # PROBABILITY AND METRICS
        # ==========================================

        probabilities = model.predict_proba(X_test)

        # Align probability columns to class IDs 0, 1, 2.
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

        auc = float("nan")

        if y_test.nunique() == 3:

            auc = roc_auc_score(
                y_test,
                aligned_probabilities,
                labels=[0, 1, 2],
                multi_class="ovr",
                average="macro",
            )

        results.append({
            "Model": model_name,
            "Fold": fold + 1,
            "Training rows": len(X_train),
            "Testing rows": len(X_test),
            "Accuracy": accuracy,
            "Balanced accuracy": balanced_accuracy,
            "Baseline accuracy": baseline_accuracy,
            "Baseline balanced accuracy": (
                baseline_balanced_accuracy
            ),
            "Macro ROC AUC": auc,
        })

        print(f"Accuracy: {accuracy:.4f}")

        print(
            "Balanced accuracy:",
            f"{balanced_accuracy:.4f}",
        )

        print(f"Macro ROC AUC: {auc:.4f}")

        print("\nPredicted class distribution:")

        predicted_counts = (
            pd.Series(predictions)
            .map(CLASS_NAMES)
            .value_counts()
            .reindex(
                ["DOWN", "NEUTRAL", "UP"],
                fill_value=0,
            )
        )

        print(predicted_counts.to_string())


# ==========================================
# FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

baseline_df = pd.DataFrame(baseline_results)

print("\n" + "=" * 65)
print("INDIVIDUAL FOLD RESULTS")
print("=" * 65)

print(
    results_df[
        [
            "Model",
            "Fold",
            "Accuracy",
            "Balanced accuracy",
            "Macro ROC AUC",
        ]
    ].to_string(index=False)
)


# ==========================================
# AVERAGE MODEL PERFORMANCE
# ==========================================

summary = (
    results_df
    .groupby("Model")
    [
        [
            "Accuracy",
            "Balanced accuracy",
            "Macro ROC AUC",
        ]
    ]
    .mean()
    .sort_values(
        "Balanced accuracy",
        ascending=False,
    )
)

print("\n" + "=" * 65)
print("AVERAGE MODEL COMPARISON")
print("=" * 65)

print(summary.to_string())

print("\n" + "=" * 65)
print("AVERAGE BASELINE PERFORMANCE")
print("=" * 65)

print(
    "Accuracy:",
    f"{baseline_df['Accuracy'].mean():.4f}",
)

print(
    "Balanced accuracy:",
    f"{baseline_df['Balanced accuracy'].mean():.4f}",
)

print("\n========== COMPARISON COMPLETE ==========")
