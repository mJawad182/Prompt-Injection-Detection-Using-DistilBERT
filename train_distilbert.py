
import torch
import pandas as pd

from transformers import AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    "models/distilbert"
)


# ==========================================
# 3. LOAD DATASETS
# ==========================================

train_df = pd.read_csv("data/processed/train.csv")
val_df = pd.read_csv("data/processed/validation.csv")


# ==========================================
# 4. CREATE PYTORCH DATASET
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


# ==========================================
# 5. CREATE DATALOADERS
# ==========================================

train_dataset = PromptDataset(train_df)
val_dataset = PromptDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)


# ==========================================
# 6. LOAD DISTILBERT MODEL
# ==========================================

model = AutoModelForSequenceClassification.from_pretrained(
    "models/distilbert",
    num_labels=2
)

model.to(device)


# ==========================================
# 7. LOSS FUNCTION
# ==========================================

loss_function = torch.nn.CrossEntropyLoss()


# ==========================================
# 8. OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)


# ==========================================
# 9. TRAINING SETTINGS
# ==========================================

epochs = 3

scaler = torch.amp.GradScaler("cuda")

# Track the best validation loss
best_val_loss = float("inf")


# ==========================================
# 10. TRAINING AND VALIDATION
# ==========================================

for epoch in range(epochs):

    print(f"\n========== EPOCH {epoch + 1}/{epochs} ==========")

    # --------------------------
    # TRAINING
    # --------------------------

    model.train()

    total_train_loss = 0

    for batch in train_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

        # Backpropagation
        scaler.scale(loss).backward()

        # Gradient clipping
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update parameters
        scaler.step(optimizer)
        scaler.update()

        total_train_loss += loss.item()

    average_train_loss = total_train_loss / len(train_loader)


    # --------------------------
    # VALIDATION
    # --------------------------

    model.eval()

    total_val_loss = 0

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss

            total_val_loss += loss.item()

    average_val_loss = total_val_loss / len(val_loader)


    # --------------------------
    # DISPLAY RESULTS
    # --------------------------

    print(f"Training Loss: {average_train_loss:.4f}")
    print(f"Validation Loss: {average_val_loss:.4f}")


    # --------------------------
    # SAVE BEST MODEL
    # --------------------------

    if average_val_loss < best_val_loss:

        best_val_loss = average_val_loss

        model.save_pretrained(
            "models/distilbert_best"
        )

        tokenizer.save_pretrained(
            "models/distilbert_best"
        )

        print("Best model saved!")

    
# ==========================================
# 11. TRAINING COMPLETED
# ==========================================

print("\nFine-tuning completed!")

print("Best validation loss:", round(best_val_loss, 4))

print("Best model saved in models/distilbert_best/")
