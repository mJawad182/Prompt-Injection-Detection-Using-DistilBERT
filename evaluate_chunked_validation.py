
import torch
import pandas as pd
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. SETTINGS
# ==========================================

MODEL_PATH = "models/distilbert_best"

DATA_PATH = "data/processed/validation.csv"

MAX_LENGTH = 128
OVERLAP = 32
THRESHOLD = 0.10

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD MODEL AND TOKENIZER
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

texts = df["text"].fillna("").astype(str).tolist()
y_true = df["label"].astype(int).values

print("\nValidation prompts:", len(texts))


# ==========================================
# 4. FUNCTION TO PREDICT ONE PROMPT
# ==========================================

def predict_with_chunks(text):

    tokens = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )["input_ids"]

    content_length = (
        MAX_LENGTH -
        tokenizer.num_special_tokens_to_add(pair=False)
    )

    step = content_length - OVERLAP

    chunks = []

    for start in range(0, len(tokens), step):

        chunk_tokens = tokens[start:start + content_length]

        if not chunk_tokens:
            break

        chunks.append(chunk_tokens)

        if start + content_length >= len(tokens):
            break

    probabilities = []

    with torch.no_grad():

        for chunk_tokens in chunks:

            chunk_text = tokenizer.decode(
                chunk_tokens,
                skip_special_tokens=True
            )

            inputs = tokenizer(
                chunk_text,
                add_special_tokens=True,
                max_length=MAX_LENGTH,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
                verbose=False
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            outputs = model(**inputs)

            probs = torch.softmax(
                outputs.logits,
                dim=1
            )

            malicious_probability = probs[0, 1].item()

            probabilities.append(malicious_probability)

    # Use the highest probability among all chunks
    return max(probabilities)


# ==========================================
# 5. PREDICT ALL VALIDATION PROMPTS
# ==========================================

chunked_scores = []

print("\nStarting chunked predictions...")

for i, text in enumerate(texts):

    score = predict_with_chunks(text)

    chunked_scores.append(score)

    if (i + 1) % 25 == 0:
        print(
            f"Processed {i + 1}/{len(texts)} prompts"
        )


# ==========================================
# 6. GENERATE PREDICTIONS
# ==========================================

chunked_scores = np.array(chunked_scores)

y_chunked = (
    chunked_scores >= THRESHOLD
).astype(int)


# ==========================================
# 7. EVALUATE RESULTS
# ==========================================

print("\n========== CHUNKED VALIDATION RESULTS ==========")

print("Threshold:", THRESHOLD)

print(
    "Accuracy:",
    round(accuracy_score(y_true, y_chunked), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_chunked))

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_chunked,
        target_names=["Benign", "Malicious"],
        digits=4
    )
)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_chunked
).ravel()

fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print("False Positive Rate:", round(fpr, 4))
print("False Positives:", fp)
print("False Negatives:", fn)


# ==========================================
# 8. SAVE RESULTS
# ==========================================

df["chunked_malicious_probability"] = chunked_scores
df["chunked_prediction"] = y_chunked

df.to_csv(
    "results/chunked_validation_results.csv",
    index=False
)

print("\nResults saved successfully!")
print("File: results/chunked_validation_results.csv")
