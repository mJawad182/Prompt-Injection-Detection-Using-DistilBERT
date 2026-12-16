
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load trained Random Forest model
model = joblib.load(
    "data/features/random_forest.pkl"
)

# 2. Load test data
X_test = load_npz("data/features/X_test.npz")

y_test = pd.read_csv(
    "data/features/y_test.csv"
).values.ravel()

# 3. Use threshold selected from validation
threshold = 0.4

# 4. Get malicious probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# 5. Convert probabilities into predictions
predictions = (probabilities >= threshold).astype(int)

# 6. Evaluate the model
print("\n========== FINAL RANDOM FOREST TEST RESULTS ==========")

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
