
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
# 3. LOAD VALIDATION DATA
# ==========================================

val_df = pd.read_csv("data/processed/validation.csv")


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


val_dataset = PromptDataset(val_df)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch in val_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


# ==========================================
# 6. EVALUATION
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n========== DISTILBERT VALIDATION RESULTS ==========")

print("Accuracy:", round(accuracy, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Benign", "Malicious"],
        digits=4
    )
)
