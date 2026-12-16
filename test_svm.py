
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load trained SVM model
model = joblib.load(
    "data/features/linear_svm.pkl"
)

# 2. Load test data
X_test = load_npz("data/features/X_test.npz")

y_test = pd.read_csv(
    "data/features/y_test.csv"
).values.ravel()

# 3. Use the threshold selected from validation
threshold = -0.0231

# 4. Get SVM decision scores
scores = model.decision_function(X_test)

# 5. Convert scores into predictions
predictions = (scores >= threshold).astype(int)

# 6. Evaluate the model
print("\n========== FINAL SVM TEST RESULTS ==========")

print("Threshold:", threshold)

print("Accuracy:", round(
    accuracy_score(y_test, predictions), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Benign", "Malicious"]
))
