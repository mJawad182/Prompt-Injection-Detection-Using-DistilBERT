
import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. SETTINGS
# ==========================================

MODEL_PATH = "models/distilbert_best"

DATA_PATH = "data/processed/validation.csv"

CHUNKED_PATH = "results/chunked_validation_results.csv"

MAX_LENGTH = 128

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD MODEL
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()

print("Model loaded successfully!")


# ==========================================
# 3. LOAD VALIDATION DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

chunked_df = pd.read_csv(CHUNKED_PATH)

texts = df["text"].fillna("").astype(str).tolist()

y_true = df["label"].astype(int).values

chunked_scores = chunked_df[
    "chunked_malicious_probability"
].values

print("\nValidation prompts:", len(texts))


# ==========================================
# 4. ORIGINAL MODEL PREDICTIONS
# ==========================================

original_scores = []

print("\nCalculating original predictions...")

with torch.no_grad():

    for i, text in enumerate(texts):

        inputs = tokenizer(
            text,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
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
        )

        original_scores.append(
            probabilities[0, 1].item()
        )

        if (i + 1) % 25 == 0:
            print(f"Processed {i + 1}/{len(texts)}")


original_scores = np.array(original_scores)


# ==========================================
# 5. COMBINE BOTH PREDICTIONS
# ==========================================

combined_scores = (
    original_scores + chunked_scores
) / 2

print("\nCombined probabilities calculated!")


# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def evaluate(scores, threshold):

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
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
        "FP": fp,
        "FN": fn,
        "FPR": fp / (fp + tn)
    }


# ==========================================
# 7. COMPARE AT THRESHOLD 0.10
# ==========================================

print("\n========== COMPARISON AT THRESHOLD 0.10 ==========")

for name, scores in [
    ("Original", original_scores),
    ("Chunked", chunked_scores),
    ("Combined", combined_scores)
]:

    metrics = evaluate(scores, 0.10)

    print(f"\n{name} Model:")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


# ==========================================
# 8. TUNE COMBINED THRESHOLD
# ==========================================

results = []

for threshold in np.arange(0.01, 1.00, 0.01):

    metrics = evaluate(combined_scores, threshold)

    results.append({
        "threshold": threshold,
        **metrics
    })

results_df = pd.DataFrame(results)

best_f1 = results_df.loc[
    results_df["f1"].idxmax()
]

print("\n========== BEST COMBINED F1 ==========")
print(best_f1.to_string())


# ==========================================
# 9. FIND BEST RESULT WITH FP <= 2
# ==========================================

low_fp = results_df[
    results_df["FP"] <= 2
]

if not low_fp.empty:

    best_low_fp = low_fp.loc[
        low_fp["f1"].idxmax()
    ]

    print("\n========== BEST COMBINED RESULT WITH FP <= 2 ==========")
    print(best_low_fp.to_string())

else:

    print("\nNo combined threshold achieved FP <= 2.")


# ==========================================
# 10. SAVE RESULTS
# ==========================================

df["original_probability"] = original_scores

df["chunked_probability"] = chunked_scores

df["combined_probability"] = combined_scores

df.to_csv(
    "results/combined_validation_predictions.csv",
    index=False
)

results_df.to_csv(
    "results/combined_threshold_results.csv",
    index=False
)

print("\nCombined validation results saved successfully!")
