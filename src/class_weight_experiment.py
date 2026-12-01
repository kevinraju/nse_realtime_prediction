
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

DATA_PATH = Path("data/reliance_features_relative.csv")

HORIZON_SECONDS = 300
N_SPLITS = 4

FEATURES = [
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

STRATEGIES = {
    "No weighting": None,
    "Balanced": "balanced",
    "Balanced subsample": "balanced_subsample",
    "Custom directional": {
        0: 1.25,
        1: 1.0,
        2: 1.25,
    },
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading relative-feature dataset...")

df = pd.read_csv(DATA_PATH)
df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
df = df.sort_values("time").reset_index(drop=True)
df = df.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)

X = df[FEATURES]
y = df["target"].astype(int)
timestamps = df["time"]

print("Total records:", len(df))
print("\nClass distribution:")
print(y.value_counts().sort_index().rename(index={
    0: "DOWN",
    1: "NEUTRAL",
    2: "UP",
}))


# --------------------------------------------------
# CHRONOLOGICAL FOLDS WITH 5-MINUTE PURGE
# --------------------------------------------------

boundaries = np.linspace(
    0,
    len(df),
    N_SPLITS + 2,
    dtype=int,
)

folds = []

for fold_number in range(N_SPLITS):
    train_end = boundaries[fold_number + 1]
    test_end = boundaries[fold_number + 2]

    test_start_time = timestamps.iloc[train_end]

    train_indices = np.arange(train_end)
    test_indices = np.arange(train_end, test_end)

    # Remove training observations whose 5-minute
    # prediction horizon could overlap the test period.
    train_mask = (
        timestamps.iloc[:train_end]
        + pd.Timedelta(seconds=HORIZON_SECONDS)
    ) < test_start_time

    train_indices = train_indices[train_mask.to_numpy()]

    folds.append((train_indices, test_indices))

    print(
        f"\nFold {fold_number + 1}: "
        f"Training rows = {len(train_indices):,}, "
        f"Test rows = {len(test_indices):,}"
    )


# --------------------------------------------------
# RUN CLASS-WEIGHT EXPERIMENT
# --------------------------------------------------

results = []

for strategy_name, class_weight in STRATEGIES.items():

    print("\n" + "=" * 70)
    print("STRATEGY:", strategy_name)
    print("=" * 70)

    for fold_number, (train_indices, test_indices) in enumerate(folds):

        X_train = X.iloc[train_indices]
        y_train = y.iloc[train_indices]

        X_test = X.iloc[test_indices]
        y_test = y.iloc[test_indices]

        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=15,
            max_features="sqrt",
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)

        accuracy = accuracy_score(y_test, predictions)
        balanced_accuracy = balanced_accuracy_score(
            y_test, predictions
        )

        macro_auc = roc_auc_score(
            y_test,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=model.classes_,
        )

        precision, recall, _, support = (
            precision_recall_fscore_support(
                y_test,
                predictions,
                labels=[0, 1, 2],
                zero_division=0,
            )
        )

        predicted_counts = pd.Series(
            predictions
        ).value_counts().reindex([0, 1, 2], fill_value=0)

        results.append({
            "Strategy": strategy_name,
            "Fold": fold_number + 1,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "Macro AUC": macro_auc,
            "DOWN Precision": precision[0],
            "DOWN Recall": recall[0],
            "NEUTRAL Precision": precision[1],
            "NEUTRAL Recall": recall[1],
            "UP Precision": precision[2],
            "UP Recall": recall[2],
        })

        print(f"\nFold {fold_number + 1}")
        print(f"Accuracy:          {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print(f"Macro AUC:         {macro_auc:.4f}")

        print("\nPer-class precision:")
        print(f"DOWN:    {precision[0]:.4f}")
        print(f"NEUTRAL: {precision[1]:.4f}")
        print(f"UP:      {precision[2]:.4f}")

        print("\nPer-class recall:")
        print(f"DOWN:    {recall[0]:.4f}")
        print(f"NEUTRAL: {recall[1]:.4f}")
        print(f"UP:      {recall[2]:.4f}")

        print("\nPredicted class counts:")
        print(predicted_counts.rename(index={
            0: "DOWN",
            1: "NEUTRAL",
            2: "UP",
        }).to_string())

        # Fold 4 is reported separately as an
        # exploratory check, not used for selection.
        if fold_number == 3:
            print("\nFold 4 confusion matrix:")
            print(confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1, 2],
            ))

            print("\nFold 4 classification report:")
            print(classification_report(
                y_test,
                predictions,
                labels=[0, 1, 2],
                target_names=CLASS_NAMES,
                zero_division=0,
            ))


# --------------------------------------------------
# SUMMARY: VALIDATION FOLDS 1-3
# --------------------------------------------------

results_df = pd.DataFrame(results)

validation = results_df[results_df["Fold"] <= 3]

summary = (
    validation
    .groupby("Strategy")
    .agg({
        "Accuracy": "mean",
        "Balanced Accuracy": "mean",
        "Macro AUC": "mean",
        "DOWN Precision": "mean",
        "DOWN Recall": "mean",
        "NEUTRAL Precision": "mean",
        "NEUTRAL Recall": "mean",
        "UP Precision": "mean",
        "UP Recall": "mean",
    })
    .sort_values("Balanced Accuracy", ascending=False)
)

print("\n" + "=" * 70)
print("VALIDATION SUMMARY — FOLDS 1-3")
print("=" * 70)

print(summary.round(4).to_string())

print("\nFold 4 exploratory results:")
print(
    results_df[results_df["Fold"] == 4]
    .set_index("Strategy")[
        ["Accuracy", "Balanced Accuracy", "Macro AUC",
         "DOWN Precision", "NEUTRAL Precision", "UP Precision"]
    ]
    .round(4)
    .to_string()
)

print("\nExperiment completed.")
