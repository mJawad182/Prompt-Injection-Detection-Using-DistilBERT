
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load saved validation predictions
df = pd.read_csv(
    "results/chunked_validation_results.csv"
)

y_true = df["label"].values
scores = df["chunked_malicious_probability"].values

results = []

# Test thresholds from 0.10 to 0.99
thresholds = np.arange(0.10, 1.00, 0.01)

for threshold in thresholds:

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "false_positives": fp,
        "false_negatives": fn,
        "fpr": fp / (fp + tn)
    })

results_df = pd.DataFrame(results)

# Best F1 threshold
best_f1 = results_df.loc[
    results_df["f1"].idxmax()
]

print("\n========== BEST F1 THRESHOLD ==========")
print(best_f1.to_string())

# Find thresholds with no more than 2 false positives
# This matches the original model's FP count.
low_fp_results = results_df[
    results_df["false_positives"] <= 2
]

if not low_fp_results.empty:

    best_low_fp = low_fp_results.loc[
        low_fp_results["f1"].idxmax()
    ]

    print("\n========== BEST RESULT WITH FP <= 2 ==========")
    print(best_low_fp.to_string())

else:
    print("\nNo threshold achieved 2 or fewer false positives.")

# Save all threshold results
results_df.to_csv(
    "results/chunked_threshold_results.csv",
    index=False
)

print("\nAll threshold results saved!")
