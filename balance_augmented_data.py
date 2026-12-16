
import pandas as pd

train = pd.read_csv("data/processed/train.csv")
augmented = pd.read_csv(
    "data/processed/clean_attack_variations.csv"
)

# Keep all original training examples
original = train[["text", "label"]].copy()

# Select 271 synthetic examples from each category
synthetic_types = [
    "encoding",
    "character_noise",
    "wrapping"
]

selected = []

for attack_type in synthetic_types:
    category = augmented[
        augmented["attack_type"] == attack_type
    ]

    sample = category.sample(
        n=271,
        random_state=42
    )

    selected.append(sample[["text", "label"]])

# Combine original and selected synthetic examples
balanced = pd.concat(
    [original] + selected,
    ignore_index=True
)

balanced = balanced.drop_duplicates(
    subset=["text"]
).reset_index(drop=True)

balanced.to_csv(
    "data/processed/train_augmented_balanced.csv",
    index=False
)

print("========== FINAL TRAINING DATA ==========")
print("Total examples:", len(balanced))
print("\nLabel distribution:")
print(balanced["label"].value_counts())

print("\nSaved: data/processed/train_augmented_balanced.csv")

