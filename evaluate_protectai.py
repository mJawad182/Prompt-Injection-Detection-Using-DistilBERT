
import os
import pandas as pd
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------
# SETTINGS
# -----------------------------

MODEL_NAME = "protectai/deberta-v3-base-prompt-injection-v2"
TEST_FILE = "data/processed/test.csv"
OUTPUT_FILE = "results/protectai_predictions.csv"

MAX_LENGTH = 256
BATCH_SIZE = 2
THRESHOLD = 0.50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# LOAD TEST DATA
# -----------------------------

df = pd.read_csv(TEST_FILE)

text_column = "text" if "text" in df.columns else "prompt"

texts = df[text_column].fillna("").astype(str).tolist()
y_true = df["label"].astype(int).to_numpy()

print("Test prompts:", len(texts))

# -----------------------------
# LOAD PROTECTAI MODEL
# -----------------------------

print("\nLoading ProtectAI model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
).to(device)

model.eval()

print("Model loaded successfully!")
print("Label mapping:", model.config.id2label)

# -----------------------------
# PREDICTIONS
# -----------------------------

all_probabilities = []

print("\nStarting predictions...")

with torch.no_grad():

    for start in range(0, len(texts), BATCH_SIZE):

        batch_texts = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[:, 1]

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        print(
            f"Processed {min(start + BATCH_SIZE, len(texts))}"
            f"/{len(texts)} prompts"
        )

# -----------------------------
# EVALUATION
# -----------------------------

y_prob = np.array(all_probabilities)
y_pred = (y_prob >= THRESHOLD).astype(int)

print("\n========== PROTECTAI RESULTS ==========")
print("Threshold:", THRESHOLD)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, zero_division=0))
print("Recall:", recall_score(y_true, y_pred, zero_division=0))
print("F1:", f1_score(y_true, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Benign", "Malicious"],
        zero_division=0
    )
)

# -----------------------------
# SAVE RESULTS
# -----------------------------

os.makedirs("results", exist_ok=True)

result_df = pd.DataFrame({
    "text": texts,
    "true_label": y_true,
    "predicted_label": y_pred,
    "injection_probability": y_prob
})

result_df.to_csv(OUTPUT_FILE, index=False)

print("\nPredictions saved to:", OUTPUT_FILE)
