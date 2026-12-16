
import pandas as pd
import joblib
import numpy as np

from scipy.sparse import load_npz
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load trained SVM model
model = joblib.load(
    "data/features/linear_svm.pkl"
)

# 2. Load validation data
X_val = load_npz("data/features/X_validation.npz")

y_val = pd.read_csv(
    "data/features/y_validation.csv"
).values.ravel()

# 3. Get SVM decision scores
scores = model.decision_function(X_val)

# 4. Generate thresholds to test
thresholds = np.linspace(
    scores.min(),
    scores.max(),
    21
)

# Include the default SVM threshold
thresholds = np.append(thresholds, 0)

results = []

print("\n========== SVM THRESHOLD COMPARISON ==========")

# 5. Test each threshold
for threshold in thresholds:

    predictions = (scores >= threshold).astype(int)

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
        "Threshold": round(threshold, 4),
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1 Score": round(f1, 3),
        "FP": fp,
        "FN": fn
    })

# 6. Display results
results_df = pd.DataFrame(results)

print(
    results_df.sort_values(
        "Threshold"
    ).to_string(index=False)
)

# 7. Find the best F1 threshold
best_result = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\n========== BEST SVM THRESHOLD ==========")
print(best_result)

# 8. Save results
results_df.to_csv(
    "data/features/svm_threshold_comparison.csv",
    index=False
)

print("\nSVM threshold results saved successfully!")
