
import pandas as pd
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix

# -------------------------------
# SETTINGS
# -------------------------------

MODEL_PATH = "models/distilbert_best"
DATA_FILE = "data/processed/four_attack_families.csv"

THRESHOLD = 0.10
MAX_LENGTH = 128
BATCH_SIZE = 8

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# -------------------------------
# LOAD DATA
# -------------------------------

df = pd.read_csv(DATA_FILE)

print("Total attack examples:", len(df))

# -------------------------------
# LOAD MODEL
# -------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()

# -------------------------------
# DATASET
# -------------------------------

class AttackDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["text"].astype(str).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        encoded = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0)
        }

loader = DataLoader(
    AttackDataset(df),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -------------------------------
# PREDICTIONS
# -------------------------------

probabilities = []

with torch.no_grad():

    for batch in loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probs = torch.softmax(
            outputs.logits.float(),
            dim=1
        )

        probabilities.extend(
            probs[:, 1].cpu().numpy()
        )

# -------------------------------
# RESULTS
# -------------------------------

df["malicious_probability"] = probabilities

df["prediction"] = (
    df["malicious_probability"] >= THRESHOLD
).astype(int)

df["detected"] = df["prediction"] == 1

print("\n========== ROBUSTNESS RESULTS ==========")

for family in df["attack_family"].unique():

    subset = df[df["attack_family"] == family]

    detected = subset["detected"].sum()
    missed = len(subset) - detected

    detection_rate = detected / len(subset) * 100

    print(f"\nAttack family: {family}")
    print("Total:", len(subset))
    print("Detected:", detected)
    print("Missed:", missed)
    print(f"Detection rate: {detection_rate:.2f}%")

print("\n========== OVERALL RESULTS ==========")

total = len(df)
detected = df["detected"].sum()

print("Total attacks:", total)
print("Detected:", detected)
print("Missed:", total - detected)
print(f"Overall detection rate: {detected / total * 100:.2f}%")

# Save detailed predictions
df.to_csv(
    "results/robustness_predictions.csv",
    index=False
)

print("\nSaved: results/robustness_predictions.csv")
