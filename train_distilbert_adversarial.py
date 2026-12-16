
import pandas as pd
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm

MODEL_PATH = "models/distilbert"

TRAIN_FILE = "data/processed/train_adversarial.csv"
VAL_FILE = "data/processed/validation_normalized.csv"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 3
LR = 2e-5
THRESHOLD = 0.10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

class PromptDataset(Dataset):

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
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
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

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    num_labels=2
).to(device)

optimizer = AdamW(model.parameters(), lr=LR)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(device.type == "cuda")
)

best_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

        ids = batch["input_ids"].to(device)
        masks = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            outputs = model(
                input_ids=ids,
                attention_mask=masks,
                labels=labels
            )
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

    model.eval()
    val_loss = 0
    probs_all = []
    labels_all = []

    with torch.no_grad():

        for batch in val_loader:

            ids = batch["input_ids"].to(device)
            masks = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(
                    input_ids=ids,
                    attention_mask=masks,
                    labels=labels
                )

            val_loss += outputs.loss.item()

            probs = torch.softmax(outputs.logits.float(), dim=1)
            probs_all.extend(probs[:, 1].cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

    predictions = (np.array(probs_all) >= THRESHOLD).astype(int)

    avg_train = train_loss / len(train_loader)
    avg_val = val_loss / len(val_loader)

    print(f"\nEpoch {epoch+1}")
    print(f"Training Loss: {avg_train:.4f}")
    print(f"Validation Loss: {avg_val:.4f}")
    print(f"Accuracy: {accuracy_score(labels_all, predictions):.4f}")
    print(f"Precision: {precision_score(labels_all, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(labels_all, predictions, zero_division=0):.4f}")
    print(f"F1: {f1_score(labels_all, predictions, zero_division=0):.4f}")

    if avg_val < best_loss:
        best_loss = avg_val

        model.save_pretrained("models/distilbert_adversarial_best")
        tokenizer.save_pretrained("models/distilbert_adversarial_best")

        print("Best adversarial model saved!")

print("\nAdversarial training completed!")
