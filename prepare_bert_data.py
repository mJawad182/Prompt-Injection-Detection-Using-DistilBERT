
import pandas as pd
import torch
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader

# 1. Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("models/distilbert")

# 2. Load our three datasets
train_df = pd.read_csv("data/processed/train.csv")
val_df = pd.read_csv("data/processed/validation.csv")
test_df = pd.read_csv("data/processed/test.csv")

# 3. Create a Dataset class
class PromptDataset(Dataset):

    def __init__(self, dataframe):

        self.texts = dataframe["text"].astype(str).tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = self.texts[index]
        label = self.labels[index]

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# 4. Create datasets
train_dataset = PromptDataset(train_df)
val_dataset = PromptDataset(val_df)
test_dataset = PromptDataset(test_df)

# 5. Create DataLoaders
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

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)

# 6. Check one batch
batch = next(iter(train_loader))

print("========== DATA PREPARATION RESULTS ==========")

print("Training prompts:", len(train_dataset))
print("Validation prompts:", len(val_dataset))
print("Testing prompts:", len(test_dataset))

print("\nOne training batch:")
print("Input IDs shape:", batch["input_ids"].shape)
print("Attention Mask shape:", batch["attention_mask"].shape)
print("Labels shape:", batch["labels"].shape)

print("\nFirst 8 labels:")
print(batch["labels"])

print("\nData preparation completed successfully!")
