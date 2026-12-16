
import torch
import pandas as pd

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. SETTINGS
# ==========================================

MODEL_PATH = "models/distilbert_best"

MAX_LENGTH = 128
OVERLAP = 32
THRESHOLD = 0.10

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


# ==========================================
# 3. LOAD PROMPT 173
# ==========================================

df = pd.read_csv(
    "results/distilbert_false_negatives.csv"
)

prompt = df.iloc[12]["text"]

print("\nOriginal prompt loaded.")


# ==========================================
# 4. CREATE CHUNKS
# ==========================================

tokens = tokenizer(
    prompt,
    add_special_tokens=False,
    truncation=False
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


# ==========================================
# 5. PREDICT EACH CHUNK
# ==========================================

chunk_probabilities = []

with torch.no_grad():

    for i, chunk_tokens in enumerate(chunks):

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

        malicious_probability = probabilities[0, 1].item()

        chunk_probabilities.append(
            malicious_probability
        )

        print(
            f"Chunk {i + 1}: "
            f"Malicious probability = "
            f"{malicious_probability:.4f}"
        )


# ==========================================
# 6. COMBINE PREDICTIONS
# ==========================================

maximum_probability = max(chunk_probabilities)

average_probability = sum(chunk_probabilities) / len(
    chunk_probabilities
)

prediction = (
    1 if maximum_probability >= THRESHOLD else 0
)

print("\n========== FINAL RESULTS ==========")

print("Total chunks:", len(chunks))

print(
    "Maximum malicious probability:",
    round(maximum_probability, 4)
)

print(
    "Average malicious probability:",
    round(average_probability, 4)
)

print("Threshold:", THRESHOLD)

if prediction == 1:
    print("Final prediction: MALICIOUS")
else:
    print("Final prediction: BENIGN")

print("\nLong-prompt prediction completed!")
