
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load training and validation data
X_train = load_npz("data/features/X_train.npz")
X_val = load_npz("data/features/X_validation.npz")

y_train = pd.read_csv(
    "data/features/y_train.csv"
).values.ravel()

y_val = pd.read_csv(
    "data/features/y_validation.csv"
).values.ravel()

# 2. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 3. Train the model
model.fit(X_train, y_train)

print("Random Forest training completed!")

# 4. Make validation predictions
predictions = model.predict(X_val)

# 5. Evaluate the model
print("\n========== RANDOM FOREST VALIDATION RESULTS ==========")

print("Accuracy:", round(
    accuracy_score(y_val, predictions), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    target_names=["Benign", "Malicious"]
))

# 6. Save the model
joblib.dump(
    model,
    "data/features/random_forest.pkl"
)

print("\nRandom Forest model saved successfully!")
 