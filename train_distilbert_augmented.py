
import pandas as pd
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from tqdm import tqdm

# -------------------------------
# 1. SETTINGS
# -------------------------------

MODEL_PATH = "models/distilbert"
TRAIN_FILE = "data/processed/train_augmented_balanced.csv"
VAL_FILE = "data/processed/validation.csv"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# -------------------------------
# 2. LOAD DATA
# -------------------------------

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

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
            max_length=MAX_LENGTH,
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

train_loader = DataLoader(
    PromptDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    PromptDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -------------------------------
# 3. LOAD FRESH MODEL
# -------------------------------

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    num_labels=2
)

model.to(device)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(device.type == "cuda")
)

# -------------------------------
# 4. TRAINING
# -------------------------------

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    # ---------------------------
    # VALIDATION
    # ---------------------------

    model.eval()
    total_val_loss = 0
    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

            total_val_loss += outputs.loss.item()

            probs = torch.softmax(
                outputs.logits.float(),
                dim=1
            )

            predictions.extend(
                probs[:, 1].cpu().numpy()
            )

            actual_labels.extend(labels.cpu().numpy())

    avg_val_loss = total_val_loss / len(val_loader)

    # Use the same 0.10 threshold as the original baseline
    predicted_labels = (
        np.array(predictions) >= 0.10
    ).astype(int)

    accuracy = accuracy_score(
        actual_labels, predicted_labels
    )

    precision = precision_score(
        actual_labels, predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        actual_labels, predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels, predicted_labels,
        zero_division=0
    )

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {avg_train_loss:.4f}")
    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        model.save_pretrained(
            "models/distilbert_augmented_best"
        )

        tokenizer.save_pretrained(
            "models/distilbert_augmented_best"
        )

        print("Best augmented model saved!")

print("\nTraining completed!")
