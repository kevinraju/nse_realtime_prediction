
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.dummy import DummyClassifier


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

CONFIDENCE_THRESHOLDS = [0.38, 0.40, 0.42, 0.45, 0.50]
MIN_VALIDATION_COVERAGE = 0.10


# ==========================================
# LOAD DATA
# ==========================================

print("Loading relative-feature RELIANCE dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"{DATA_PATH} not found. "
        "Run python .\\src\\prepare_data.py first."
    )

df = pd.read_csv(DATA_PATH)
df = df.sort_values("time").reset_index(drop=True)

missing = [
    column
    for column in FEATURE_COLUMNS + ["time", "target"]
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

X = df[FEATURE_COLUMNS]
y = df["target"].astype(int)
timestamps = df["time"].astype("int64")

if sorted(y.unique().tolist()) != [0, 1, 2]:
    raise ValueError(
        "Expected target labels 0=DOWN, 1=NEUTRAL, 2=UP."
    )

print(f"Total records: {len(df):,}")
print("\nOverall class distribution:")
print(y.value_counts().sort_index().rename(index=CLASS_NAMES))


# ==========================================
# WALK-FORWARD SPLIT SETUP
# ==========================================

initial_train_end = len(df) // (N_SPLITS + 1)
test_size = (len(df) - initial_train_end) // N_SPLITS

results = []

validation_actual = []
validation_predicted = []
validation_confidence = []

holdout_actual = None
holdout_predicted = None
holdout_confidence = None
holdout_baseline_predictions = None


# ==========================================
# WALK-FORWARD TRAINING
# ==========================================

for fold in range(N_SPLITS):

    train_end = initial_train_end + fold * test_size
    test_start = train_end

    test_end = (
        len(df)
        if fold == N_SPLITS - 1
        else test_start + test_size
    )

    test_start_time = timestamps.iloc[test_start]

    train_mask = (
        timestamps.iloc[:train_end] + HORIZON_SECONDS
    ) < test_start_time

    X_train = X.iloc[:train_end].loc[train_mask]
    y_train = y.iloc[:train_end].loc[train_mask]

    X_test = X.iloc[test_start:test_end]
    y_test = y.iloc[test_start:test_end]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    print(f"\nTraining fold {fold + 1}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    max_confidence = probabilities.max(axis=1)

    # ======================================
    # BASELINE MODEL
    # ======================================

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    # ======================================
    # ACTUAL VS PREDICTED DISTRIBUTION
    # ======================================

    print("\n--- ACTUAL VS PREDICTED CLASS DISTRIBUTION ---")

    for class_id, class_name in CLASS_NAMES.items():

        actual_count = (y_test == class_id).sum()
        predicted_count = (predictions == class_id).sum()

        print(
            f"{class_name:8} | "
            f"Actual: {actual_count:7,} "
            f"({actual_count / len(y_test) * 100:5.2f}%) | "
            f"Predicted: {predicted_count:7,} "
            f"({predicted_count / len(y_test) * 100:5.2f}%)"
        )

    # ======================================
    # MEAN CLASS PROBABILITIES
    # ======================================

    print("\n--- MEAN PREDICTED CLASS PROBABILITIES ---")

    for column, class_id in enumerate(model.classes_):

        print(
            f"{CLASS_NAMES[class_id]:8}: "
            f"{probabilities[:, column].mean():.4f}"
        )

    # ======================================
    # CONFIDENCE DISTRIBUTION
    # ======================================

    print("\n--- PREDICTION CONFIDENCE DISTRIBUTION ---")

    bins = [0.0, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01]

    for i in range(len(bins) - 1):

        count = (
            (max_confidence >= bins[i])
            & (max_confidence < bins[i + 1])
        ).sum()

        print(
            f"{bins[i]:.2f} to {bins[i + 1]:.2f}: "
            f"{count:,} predictions"
        )

    print(
        "Mean maximum probability:",
        f"{max_confidence.mean():.4f}"
    )

    # ======================================
    # COLLECT VALIDATION OR HOLDOUT DATA
    # ======================================

    if fold < N_SPLITS - 1:

        validation_actual.extend(y_test.to_numpy())
        validation_predicted.extend(predictions)
        validation_confidence.extend(max_confidence)

    else:

        holdout_actual = y_test.to_numpy()
        holdout_predicted = predictions
        holdout_confidence = max_confidence
        holdout_baseline_predictions = baseline_predictions

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2],
    )

    print("\n--- CONFUSION MATRIX ---")
    print("                 Pred DOWN  Pred NEUTRAL  Pred UP")

    print(
        f"Actual DOWN      {cm[0][0]:9,}  "
        f"{cm[0][1]:12,}  {cm[0][2]:8,}"
    )

    print(
        f"Actual NEUTRAL   {cm[1][0]:9,}  "
        f"{cm[1][1]:12,}  {cm[1][2]:8,}"
    )

    print(
        f"Actual UP        {cm[2][0]:9,}  "
        f"{cm[2][1]:12,}  {cm[2][2]:8,}"
    )

    # ======================================
    # EVALUATION METRICS
    # ======================================

    accuracy = accuracy_score(y_test, predictions)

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

    auc = float("nan")

    if y_test.nunique() == 3 and len(model.classes_) == 3:

        auc = roc_auc_score(
            y_test,
            probabilities,
            labels=[0, 1, 2],
            multi_class="ovr",
            average="macro",
        )

    results.append({
        "Fold": fold + 1,
        "Training rows": len(X_train),
        "Testing rows": len(X_test),
        "Accuracy": accuracy,
        "Balanced accuracy": balanced_accuracy,
        "Baseline accuracy": baseline_accuracy,
        "Baseline balanced accuracy": baseline_balanced_accuracy,
        "Macro ROC AUC": auc,
    })

    print(f"\n========== FOLD {fold + 1} RESULTS ==========")
    print(f"Training rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")

    print(
        "Baseline balanced accuracy:",
        f"{baseline_balanced_accuracy:.4f}",
    )

    print(f"Macro ROC AUC: {auc:.4f}")

    print("\n--- CLASSIFICATION REPORT ---")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=["DOWN", "NEUTRAL", "UP"],
            zero_division=0,
        )
    )


# ==========================================
# WALK-FORWARD SUMMARY
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== RELATIVE-FEATURE WALK-FORWARD SUMMARY ==========")
print(results_df.to_string(index=False))

print(
    "\nAverage accuracy:",
    f"{results_df['Accuracy'].mean():.4f}",
)

print(
    "Average balanced accuracy:",
    f"{results_df['Balanced accuracy'].mean():.4f}",
)

print(
    "Average baseline accuracy:",
    f"{results_df['Baseline accuracy'].mean():.4f}",
)

print(
    "Average baseline balanced accuracy:",
    f"{results_df['Baseline balanced accuracy'].mean():.4f}",
)

print(
    "Average macro ROC AUC:",
    f"{results_df['Macro ROC AUC'].mean():.4f}",
)


# ==========================================
# SELECT THRESHOLD USING FOLDS 1-3
# ==========================================

print("\n========== THRESHOLD SELECTION: FOLDS 1-3 ==========")

validation_actual = pd.Series(validation_actual).to_numpy()
validation_predicted = pd.Series(validation_predicted).to_numpy()
validation_confidence = pd.Series(validation_confidence).to_numpy()

if len(validation_actual) == 0:
    raise RuntimeError(
        "Validation data is empty. "
        "Check the fold collection logic."
    )

validation_results = []

for threshold in CONFIDENCE_THRESHOLDS:

    selected = validation_confidence >= threshold

    selected_count = int(selected.sum())
    coverage = selected_count / len(validation_actual)

    if selected_count == 0:
        selected_accuracy = 0.0
    else:
        selected_accuracy = accuracy_score(
            validation_actual[selected],
            validation_predicted[selected],
        )

    validation_results.append({
        "Threshold": threshold,
        "Selected predictions": selected_count,
        "Coverage": coverage,
        "Selected accuracy": selected_accuracy,
    })

validation_df = pd.DataFrame(validation_results)

print(validation_df.to_string(index=False))

eligible = validation_df[
    validation_df["Coverage"] >= MIN_VALIDATION_COVERAGE
]

if eligible.empty:
    raise RuntimeError(
        "No confidence threshold meets the minimum validation coverage."
    )

best_row = eligible.sort_values(
    ["Selected accuracy", "Coverage"],
    ascending=[False, False],
).iloc[0]

chosen_threshold = float(best_row["Threshold"])

print("\nChosen confidence threshold:", chosen_threshold)

print(
    "Validation coverage:",
    f"{best_row['Coverage']:.2%}",
)

print(
    "Validation selected accuracy:",
    f"{best_row['Selected accuracy']:.4f}",
)


# ==========================================
# FINAL EVALUATION USING FOLD 4 ONLY
# ==========================================

print("\n========== FINAL HOLDOUT TEST: FOLD 4 ==========")

if holdout_actual is None:
    raise RuntimeError("Fold 4 holdout results were not collected.")

holdout_selected = holdout_confidence >= chosen_threshold

selected_count = int(holdout_selected.sum())
total_count = len(holdout_actual)

coverage = selected_count / total_count

print("Chosen threshold:", chosen_threshold)

print(
    f"Selected predictions: {selected_count:,} / {total_count:,}"
)

print(f"Coverage: {coverage:.2%}")

print(
    "Unfiltered fold 4 accuracy:",
    f"{accuracy_score(holdout_actual, holdout_predicted):.4f}",
)

if selected_count == 0:

    print("No fold 4 predictions meet the chosen threshold.")

else:

    selected_actual = holdout_actual[holdout_selected]
    selected_predicted = holdout_predicted[holdout_selected]
    selected_baseline = holdout_baseline_predictions[holdout_selected]

    # ======================================
    # SELECTED CLASS DISTRIBUTIONS
    # ======================================

    print("\n--- SELECTED ACTUAL CLASS DISTRIBUTION ---")

    actual_counts = (
        pd.Series(selected_actual)
        .map(CLASS_NAMES)
        .value_counts()
        .reindex(["DOWN", "NEUTRAL", "UP"], fill_value=0)
    )

    print(actual_counts.to_string())

    print("\n--- SELECTED PREDICTED CLASS DISTRIBUTION ---")

    predicted_counts = (
        pd.Series(selected_predicted)
        .map(CLASS_NAMES)
        .value_counts()
        .reindex(["DOWN", "NEUTRAL", "UP"], fill_value=0)
    )

    print(predicted_counts.to_string())

    # ======================================
    # FILTERED MODEL VS BASELINE
    # ======================================

    filtered_accuracy = accuracy_score(
        selected_actual,
        selected_predicted,
    )

    baseline_selected_accuracy = accuracy_score(
        selected_actual,
        selected_baseline,
    )

    print("\n--- FILTERED MODEL VS BASELINE ---")

    print(
        "Filtered model accuracy:",
        f"{filtered_accuracy:.4f}",
    )

    print(
        "Majority-class baseline accuracy:",
        f"{baseline_selected_accuracy:.4f}",
    )

    print(
        "Accuracy difference:",
        f"{filtered_accuracy - baseline_selected_accuracy:+.4f}",
    )

    # ======================================
    # DOWN PRECISION
    # ======================================

    down_mask = selected_predicted == 0

    if down_mask.sum():

        down_precision = (
            selected_actual[down_mask] == 0
        ).mean()

        print(
            f"DOWN precision: {down_precision:.4f} "
            f"({down_mask.sum():,} predictions)"
        )

    else:

        print("DOWN precision: no DOWN predictions")

    # ======================================
    # UP PRECISION
    # ======================================

    up_mask = selected_predicted == 2

    if up_mask.sum():

        up_precision = (
            selected_actual[up_mask] == 2
        ).mean()

        print(
            f"UP precision: {up_precision:.4f} "
            f"({up_mask.sum():,} predictions)"
        )

    else:

        print("UP precision: no UP predictions")

    # ======================================
    # COMBINED DIRECTIONAL PRECISION
    # ======================================

    directional_mask = down_mask | up_mask

    if directional_mask.sum():

        directional_precision = (
            selected_actual[directional_mask]
            == selected_predicted[directional_mask]
        ).mean()

        print(
            "Combined directional precision:",
            f"{directional_precision:.4f}",
        )

    else:

        print("Combined directional precision: no directional predictions")


print("\n========== EVALUATION COMPLETE ==========")

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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

# Separate thresholds will be selected for DOWN and UP.
CONFIDENCE_THRESHOLDS = [
    0.30, 0.32, 0.34, 0.36, 0.38,
    0.40, 0.42, 0.44, 0.46, 0.48,
    0.50, 0.52, 0.55, 0.58, 0.60,
]

# Each direction must cover at least 1% of all
# validation observations.
MIN_VALIDATION_COVERAGE = 0.01


# ==========================================
# LOAD DATA
# ==========================================

print("Loading relative-feature RELIANCE dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"{DATA_PATH} not found. "
        "Run python .\\src\\prepare_data.py first."
    )

df = pd.read_csv(DATA_PATH)
df = df.sort_values("time").reset_index(drop=True)

missing = [
    column
    for column in FEATURE_COLUMNS + ["time", "target"]
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

X = df[FEATURE_COLUMNS]
y = df["target"].astype(int)
timestamps = df["time"].astype("int64")

if sorted(y.unique().tolist()) != [0, 1, 2]:
    raise ValueError(
        "Expected target labels 0=DOWN, 1=NEUTRAL, 2=UP."
    )

print(f"Total records: {len(df):,}")
print("\nOverall class distribution:")
print(y.value_counts().sort_index().rename(index=CLASS_NAMES))


# ==========================================
# WALK-FORWARD SETUP
# ==========================================

initial_train_end = len(df) // (N_SPLITS + 1)
test_size = (len(df) - initial_train_end) // N_SPLITS

results = []

validation_actual = []
validation_predicted = []
validation_probabilities = []

holdout_actual = None
holdout_predicted = None
holdout_probabilities = None


# ==========================================
# WALK-FORWARD TRAINING
# ==========================================

for fold in range(N_SPLITS):

    train_end = initial_train_end + fold * test_size
    test_start = train_end

    test_end = (
        len(df)
        if fold == N_SPLITS - 1
        else test_start + test_size
    )

    test_start_time = timestamps.iloc[test_start]

    # Purge observations whose five-minute target
    # could overlap the test period.
    train_mask = (
        timestamps.iloc[:train_end] + HORIZON_SECONDS
    ) < test_start_time

    X_train = X.iloc[:train_end].loc[train_mask]
    y_train = y.iloc[:train_end].loc[train_mask]

    X_test = X.iloc[test_start:test_end]
    y_test = y.iloc[test_start:test_end]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    print(f"\nTraining fold {fold + 1}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    auc = float("nan")

    if y_test.nunique() == 3 and len(model.classes_) == 3:
        auc = roc_auc_score(
            y_test,
            probabilities,
            labels=[0, 1, 2],
            multi_class="ovr",
            average="macro",
        )

    # ======================================
    # CLASS DISTRIBUTION
    # ======================================

    print("\n--- ACTUAL VS PREDICTED DISTRIBUTION ---")

    for class_id, class_name in CLASS_NAMES.items():

        actual_count = (y_test == class_id).sum()
        predicted_count = (predictions == class_id).sum()

        print(
            f"{class_name:8} | "
            f"Actual: {actual_count:7,} | "
            f"Predicted: {predicted_count:7,}"
        )

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2],
    )

    print("\n--- CONFUSION MATRIX ---")
    print(cm)

    print("\n--- CLASSIFICATION REPORT ---")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=["DOWN", "NEUTRAL", "UP"],
            zero_division=0,
        )
    )

    # ======================================
    # SAVE VALIDATION OR HOLDOUT DATA
    # ======================================

    if fold < N_SPLITS - 1:

        validation_actual.extend(y_test.to_numpy())
        validation_predicted.extend(predictions)
        validation_probabilities.extend(probabilities)

    else:

        holdout_actual = y_test.to_numpy()
        holdout_predicted = predictions
        holdout_probabilities = probabilities

    results.append({
        "Fold": fold + 1,
        "Training rows": len(X_train),
        "Testing rows": len(X_test),
        "Accuracy": accuracy,
        "Balanced accuracy": balanced_accuracy,
        "Macro ROC AUC": auc,
    })

    print(f"\n========== FOLD {fold + 1} RESULTS ==========")
    print(f"Training rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Macro ROC AUC: {auc:.4f}")


# ==========================================
# WALK-FORWARD SUMMARY
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== WALK-FORWARD SUMMARY ==========")
print(results_df.to_string(index=False))

print(
    "\nAverage accuracy:",
    f"{results_df['Accuracy'].mean():.4f}",
)

print(
    "Average balanced accuracy:",
    f"{results_df['Balanced accuracy'].mean():.4f}",
)

print(
    "Average macro ROC AUC:",
    f"{results_df['Macro ROC AUC'].mean():.4f}",
)


# ==========================================
# PREPARE VALIDATION DATA
# ==========================================

validation_actual = np.asarray(validation_actual)
validation_predicted = np.asarray(validation_predicted)
validation_probabilities = np.asarray(validation_probabilities)

if len(validation_actual) == 0:
    raise RuntimeError("Validation data is empty.")

class_to_column = {
    class_id: column
    for column, class_id in enumerate([0, 1, 2])
}


# ==========================================
# SELECT SEPARATE DOWN AND UP THRESHOLDS
# ==========================================

print("\n========== SEPARATE DIRECTION THRESHOLD SELECTION ==========")

chosen_thresholds = {}

for class_id in [0, 2]:

    class_name = CLASS_NAMES[class_id]
    class_column = class_to_column[class_id]

    # Only consider observations where the model's
    # highest-probability prediction is this direction.
    predicted_as_direction = validation_predicted == class_id

    direction_confidence = validation_probabilities[
        :, class_column
    ]

    threshold_results = []

    print(f"\n--- {class_name} THRESHOLD RESULTS ---")

    for threshold in CONFIDENCE_THRESHOLDS:

        selected = (
            predicted_as_direction
            & (direction_confidence >= threshold)
        )

        selected_count = int(selected.sum())
        coverage = selected_count / len(validation_actual)

        if selected_count == 0:
            precision = 0.0
        else:
            precision = (
                validation_actual[selected] == class_id
            ).mean()

        threshold_results.append({
            "Threshold": threshold,
            "Selected": selected_count,
            "Coverage": coverage,
            "Precision": precision,
        })

    threshold_df = pd.DataFrame(threshold_results)

    print(threshold_df.to_string(index=False))

    eligible = threshold_df[
        threshold_df["Coverage"] >= MIN_VALIDATION_COVERAGE
    ]

    if eligible.empty:
        raise RuntimeError(
            f"No eligible threshold for {class_name}. "
            "Consider expanding the threshold range "
            "or lowering minimum coverage."
        )

    best_row = eligible.sort_values(
        ["Precision", "Coverage"],
        ascending=[False, False],
    ).iloc[0]

    chosen_thresholds[class_id] = float(
        best_row["Threshold"]
    )

    print(f"\nChosen {class_name} threshold:")
    print(chosen_thresholds[class_id])

    print(
        "Validation precision:",
        f"{best_row['Precision']:.4f}",
    )

    print(
        "Validation coverage:",
        f"{best_row['Coverage']:.2%}",
    )


# ==========================================
# FINAL HOLDOUT TEST: FOLD 4
# ==========================================

print("\n========== FINAL HOLDOUT TEST: FOLD 4 ==========")

if holdout_actual is None:
    raise RuntimeError("Fold 4 holdout data was not collected.")

holdout_actual = np.asarray(holdout_actual)
holdout_predicted = np.asarray(holdout_predicted)
holdout_probabilities = np.asarray(holdout_probabilities)

print("\nChosen DOWN threshold:", chosen_thresholds[0])
print("Chosen UP threshold:", chosen_thresholds[2])

print(
    "\nUnfiltered fold 4 accuracy:",
    f"{accuracy_score(holdout_actual, holdout_predicted):.4f}",
)

# ==========================================
# EVALUATE EACH DIRECTION
# ==========================================

direction_masks = {}

for class_id in [0, 2]:

    class_name = CLASS_NAMES[class_id]
    class_column = class_to_column[class_id]
    threshold = chosen_thresholds[class_id]

    direction_mask = (
        (holdout_predicted == class_id)
        & (
            holdout_probabilities[:, class_column]
            >= threshold
        )
    )

    direction_masks[class_id] = direction_mask

    selected_count = int(direction_mask.sum())
    coverage = selected_count / len(holdout_actual)

    print(f"\n--- {class_name} HOLDOUT RESULTS ---")

    print(f"Threshold: {threshold:.2f}")

    print(
        f"Selected predictions: "
        f"{selected_count:,} / {len(holdout_actual):,}"
    )

    print(f"Coverage: {coverage:.2%}")

    if selected_count == 0:

        print(f"{class_name} precision: no selected predictions")

    else:

        selected_actual = holdout_actual[direction_mask]

        correct_count = int(
            (selected_actual == class_id).sum()
        )

        precision = correct_count / selected_count

        recall = (
            correct_count
            / int((holdout_actual == class_id).sum())
        )

        print(f"Correct predictions: {correct_count:,}")
        print(f"{class_name} precision: {precision:.4f}")
        print(f"{class_name} recall: {recall:.4f}")


# ==========================================
# COMBINED DIRECTIONAL RESULTS
# ==========================================

combined_mask = (
    direction_masks[0] | direction_masks[2]
)

combined_count = int(combined_mask.sum())

print("\n========== COMBINED DIRECTIONAL RESULTS ==========")

print(
    f"Selected directional predictions: "
    f"{combined_count:,} / {len(holdout_actual):,}"
)

print(
    "Combined directional coverage:",
    f"{combined_count / len(holdout_actual):.2%}",
)

if combined_count > 0:

    combined_actual = holdout_actual[combined_mask]
    combined_predicted = holdout_predicted[combined_mask]

    combined_precision = (
        combined_actual == combined_predicted
    ).mean()

    print(
        "Combined directional precision:",
        f"{combined_precision:.4f}",
    )

    print(
        "Correct directional predictions:",
        f"{int((combined_actual == combined_predicted).sum()):,}",
    )

else:

    print("No directional predictions passed the thresholds.")


print("\n========== EVALUATION COMPLETE ==========")
