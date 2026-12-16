
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# 1. Load trained model and validation data
model = joblib.load(
    "data/features/logistic_regression.pkl"
)

X_val = load_npz("data/features/X_validation.npz")

y_val = pd.read_csv(
    "data/features/y_validation.csv"
).values.ravel()

# 2. Get malicious probabilities
probabilities = model.predict_proba(X_val)[:, 1]

# 3. Try different thresholds
thresholds = [
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9
]

results = []

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    # Convert probabilities into predictions
    predictions = (probabilities >= threshold).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Calculate evaluation metrics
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

# 4. Display results
results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# 5. Find threshold with highest F1 score
best_result = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\n========== BEST F1 THRESHOLD ==========")
print(best_result)

# 6. Save comparison
results_df.to_csv(
    "data/features/threshold_comparison.csv",
    index=False
)

print("\nThreshold results saved successfully!")
