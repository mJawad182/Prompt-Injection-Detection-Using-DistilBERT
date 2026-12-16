
import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

MODEL_PATH = "models/distilbert_augmented_best"
TEST_FILE = "data/processed/test.csv"

THRESHOLD = 0.10
MAX_LENGTH = 128
BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_df = pd.read_csv(TEST_FILE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

class TestDataset(Dataset):
    def __init__(self, df):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].tolist()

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
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx])
        }

loader = DataLoader(
    TestDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False
)

probabilities = []
actual = []

with torch.no_grad():
    for batch in loader:
        ids = batch["input_ids"].to(device)
        masks = batch["attention_mask"].to(device)

        outputs = model(
            input_ids=ids,
            attention_mask=masks
        )

        probs = torch.softmax(outputs.logits.float(), dim=1)

        probabilities.extend(probs[:, 1].cpu().numpy())
        actual.extend(batch["labels"].numpy())

predicted = (
    np.array(probabilities) >= THRESHOLD
).astype(int)

print("\n========== AUGMENTED MODEL TEST RESULTS ==========")
print("Threshold:", THRESHOLD)

print("Accuracy:", round(accuracy_score(actual, predicted), 4))
print("Precision:", round(precision_score(actual, predicted), 4))
print("Recall:", round(recall_score(actual, predicted), 4))
print("F1:", round(f1_score(actual, predicted), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted))

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    target_names=["Benign", "Malicious"]
))

print("\nEvaluation completed!")
