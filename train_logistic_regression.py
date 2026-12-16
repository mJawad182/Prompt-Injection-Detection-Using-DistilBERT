
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================
# 1. LOAD TF-IDF FEATURES
# =====================================

X_train = load_npz("data/features/X_train.npz")
X_val = load_npz("data/features/X_validation.npz")

y_train = pd.read_csv("data/features/y_train.csv").values.ravel()
y_val = pd.read_csv("data/features/y_validation.csv").values.ravel()

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# =====================================
# 2. CREATE LOGISTIC REGRESSION MODEL
# =====================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# =====================================
# 3. TRAIN THE MODEL
# =====================================

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")

# =====================================
# 4. MAKE VALIDATION PREDICTIONS
# =====================================

y_val_pred = model.predict(X_val)

# Get probability of malicious class (label 1)
y_val_prob = model.predict_proba(X_val)[:, 1]

# =====================================
# 5. EVALUATE THE MODEL
# =====================================

accuracy = accuracy_score(y_val, y_val_pred)

print("\n========== VALIDATION RESULTS ==========")

print("Accuracy:", round(accuracy, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_val_pred))

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_val_pred,
    target_names=["Benign", "Malicious"]
))

# =====================================
# 6. SAVE THE MODEL
# =====================================

joblib.dump(
    model,
    "data/features/logistic_regression.pkl"
)

print("\nModel saved successfully!")
