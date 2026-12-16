
import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD BEST MODEL
# ==========================================

model_path = "models/distilbert_best"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)

model.to(device)
model.eval()


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

test_df = pd.read_csv("data/processed/test.csv")


# ==========================================
# 4. CREATE DATASET
# ==========================================

class PromptDataset(Dataset):

    def __init__(self, dataframe):

        self.texts = dataframe["text"].astype(str).tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


test_dataset = PromptDataset(test_df)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

all_probabilities = []
all_labels = []

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        malicious_probabilities = probabilities[:, 1]

        all_probabilities.extend(
            malicious_probabilities.cpu().numpy()
        )

        all_labels.extend(labels.numpy())


all_probabilities = np.array(all_probabilities)
all_labels = np.array(all_labels)


# ==========================================
# 6. APPLY SELECTED THRESHOLD
# ==========================================

threshold = 0.10

predictions = (
    all_probabilities >= threshold
).astype(int)


# ==========================================
# 7. FINAL EVALUATION
# ==========================================

accuracy = accuracy_score(
    all_labels,
    predictions
)

print("\n========== FINAL DISTILBERT TEST RESULTS ==========")

print("Threshold:", threshold)

print("Accuracy:", round(accuracy, 4))

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        predictions
    )
)

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        predictions,
        target_names=["Benign", "Malicious"],
        digits=4
    )
)


# ==========================================
# 8. FALSE POSITIVE RATE
# ==========================================

tn, fp, fn, tp = confusion_matrix(
    all_labels,
    predictions,
    labels=[0, 1]
).ravel()

fpr = fp / (fp + tn)

print("False Positive Rate:", round(fpr, 4))
print("False Positives:", fp)
print("False Negatives:", fn)
