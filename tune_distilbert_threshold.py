
import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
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
# 5. GET MALICIOUS PROBABILITIES
# ==========================================

all_probabilities = []
all_labels = []

with torch.no_grad():

    for batch in val_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Convert model scores into probabilities
        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        # Probability of malicious class (1)
        malicious_probabilities = probabilities[:, 1]

        all_probabilities.extend(
            malicious_probabilities.cpu().numpy()
        )

        all_labels.extend(labels.numpy())


all_probabilities = np.array(all_probabilities)
all_labels = np.array(all_labels)


# ==========================================
# 6. TEST DIFFERENT THRESHOLDS
# ==========================================

thresholds = np.arange(0.1, 1.0, 0.05)

results = []

for threshold in thresholds:

    predictions = (
        all_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        all_labels,
        predictions
    )

    precision = precision_score(
        all_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        all_labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn)

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "FPR": round(fpr, 4),
        "FP": fp,
        "FN": fn
    })


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD TUNING RESULTS ==========")

print(results_df.to_string(index=False))


# ==========================================
# 8. FIND BEST F1 THRESHOLD
# ==========================================

best_result = results_df.loc[
    results_df["F1"].idxmax()
]

print("\n========== BEST F1 THRESHOLD ==========")

print(best_result)

print("\nThreshold tuning completed!")
