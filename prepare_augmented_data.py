
import pandas as pd

# Load original training data
train = pd.read_csv("data/processed/train.csv")

# Load generated variations
augmented = pd.read_csv(
    "data/processed/clean_attack_variations.csv"
)

# Keep only required columns
train = train[["text", "label"]]
augmented = augmented[["text", "label"]]

# Combine datasets
combined = pd.concat(
    [train, augmented],
    ignore_index=True
)

# Remove exact duplicates
combined = combined.drop_duplicates(
    subset=["text"]
).reset_index(drop=True)

# Save
combined.to_csv(
    "data/processed/train_augmented.csv",
    index=False
)

print("========== AUGMENTED TRAINING DATA ==========")
print("Original training rows:", len(train))
print("Generated rows:", len(augmented))
print("Final training rows:", len(combined))

print("\nLabel distribution:")
print(combined["label"].value_counts())

print("\nSaved: data/processed/train_augmented.csv")
