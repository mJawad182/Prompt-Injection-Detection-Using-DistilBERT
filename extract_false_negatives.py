
import os
import torch
import pandas as pd

from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ==========================================
# 1. SETTINGS
# ==========================================

MODEL_PATH = "models/distilbert_best"
TEST_FILE = "data/processed/test.csv"

MAX_LENGTH = 128
BATCH_SIZE = 8
THRESHOLD = 0.10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

test_df = pd.read_csv(TEST_FILE)

texts = test_df["text"].fillna("").astype(str).tolist()
labels = test_df["label"].tolist()

print("\nTotal test prompts:", len(texts))


# ==========================================
# 4. MAKE PREDICTIONS
# ==========================================

all_probabilities = []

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
        )

        malicious_probabilities = probabilities[:, 1]

        all_probabilities.extend(
            malicious_probabilities.cpu().numpy()
        )


# ==========================================
# 5. FIND FALSE NEGATIVES
# ==========================================

test_df["malicious_probability"] = all_probabilities

test_df["predicted_label"] = (
    test_df["malicious_probability"] >= THRESHOLD
).astype(int)

false_negatives = test_df[
    (test_df["label"] == 1) &
    (test_df["predicted_label"] == 0)
].copy()


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== FALSE NEGATIVE ANALYSIS ==========")

print("Threshold:", THRESHOLD)
print("False negatives found:", len(false_negatives))

for index, row in false_negatives.iterrows():

    print("\n" + "=" * 70)

    print("Prompt ID:", index)
    print("Actual label: Malicious")
    print("Predicted label: Benign")

    print(
        "Malicious probability:",
        round(row["malicious_probability"], 4)
    )

    print("\nPROMPT TEXT:")
    print(row["text"])


# ==========================================
# 7. SAVE RESULTS
# ==========================================

os.makedirs("results", exist_ok=True)

output_file = "results/distilbert_false_negatives.csv"

false_negatives[
    ["text", "label", "malicious_probability", "predicted_label"]
].to_csv(output_file, index=False)

print("\n==========================================")
print("False negative analysis completed!")
print("Results saved to:", output_file)
