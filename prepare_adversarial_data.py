
import pandas as pd
import re
import unicodedata

# -------------------------------
# TEXT NORMALIZATION
# -------------------------------

def normalize_text(text):
    text = str(text)

    # Standardize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove zero-width and invisible formatting characters
    text = re.sub(r"[\u200B-\u200F\uFEFF]", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# -------------------------------
# LOAD ORIGINAL TRAINING DATA
# -------------------------------

train = pd.read_csv("data/processed/train.csv")

train = train[["text", "label"]].copy()

# Normalize original training prompts
train["text"] = train["text"].apply(normalize_text)


# -------------------------------
# LOAD GENERATED ATTACKS
# -------------------------------

attacks = pd.read_csv(
    "data/processed/four_attack_families.csv"
)

# Select a limited number from each family
selected = []

limits = {
    "encoding": 160,
    "character_noise": 160,
    "wrapping": 160,
    "paraphrasing": 60
}

for family, limit in limits.items():

    subset = attacks[
        attacks["attack_family"] == family
    ]

    sample = subset.sample(
        n=min(limit, len(subset)),
        random_state=42
    )

    selected.append(sample[["text", "label"]])

adversarial = pd.concat(
    selected,
    ignore_index=True
)

adversarial["text"] = adversarial["text"].apply(
    normalize_text
)


# -------------------------------
# COMBINE DATA
# -------------------------------

final_train = pd.concat(
    [train, adversarial],
    ignore_index=True
)

final_train = final_train.drop_duplicates(
    subset=["text"]
).reset_index(drop=True)

final_train.to_csv(
    "data/processed/train_adversarial.csv",
    index=False
)

# Normalize validation and test separately.
# Do not add their examples to training.

for split in ["validation", "test"]:

    df = pd.read_csv(
        f"data/processed/{split}.csv"
    )

    df["text"] = df["text"].apply(normalize_text)

    df.to_csv(
        f"data/processed/{split}_normalized.csv",
        index=False
    )


# -------------------------------
# RESULTS
# -------------------------------

print("\n========== ADVERSARIAL DATA ==========")

print("Original training rows:", len(train))
print("Selected attack variations:", len(adversarial))
print("Final training rows:", len(final_train))

print("\nLabel distribution:")
print(final_train["label"].value_counts())

print("\nSaved:")
print("data/processed/train_adversarial.csv")
print("data/processed/validation_normalized.csv")
print("data/processed/test_normalized.csv")
