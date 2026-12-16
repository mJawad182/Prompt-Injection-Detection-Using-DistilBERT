
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load trained Random Forest model
model = joblib.load(
    "data/features/random_forest.pkl"
)

# 2. Load validation data
X_val = load_npz("data/features/X_validation.npz")

y_val = pd.read_csv(
    "data/features/y_validation.csv"
).values.ravel()

# 3. Get malicious probabilities
probabilities = model.predict_proba(X_val)[:, 1]

# 4. Test different thresholds
thresholds = [
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9
]

results = []

print("\n========== RANDOM FOREST THRESHOLD COMPARISON ==========")

# 5. Evaluate each threshold
for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1 Score": round(f1, 3),
        "FP": fp,
        "FN": fn
    })

# 6. Display results
results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# 7. Find best F1 threshold
best_result = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\n========== BEST RANDOM FOREST THRESHOLD ==========")
print(best_result)

# 8. Save results
results_df.to_csv(
    "data/features/rf_threshold_comparison.csv",
    index=False
)

print("\nRandom Forest threshold results saved successfully!")
