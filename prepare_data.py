
import pandas as pd
from pathlib import Path

RAW_FOLDER = Path("data/raw")
PROCESSED_FOLDER = Path("data/processed")

PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

# 1. Load Deepset
deepset_train = pd.read_csv(RAW_FOLDER / "deepset_train.csv")
deepset_test = pd.read_csv(RAW_FOLDER / "deepset_test.csv")

deepset = pd.concat(
    [deepset_train, deepset_test],
    ignore_index=True
)

deepset = deepset[["text", "label"]].copy()
deepset["source"] = "deepset"

# 2. Load Jackhhao
jack_train = pd.read_csv(RAW_FOLDER / "jackhhao_train.csv")
jack_test = pd.read_csv(RAW_FOLDER / "jackhhao_test.csv")

jack = pd.concat(
    [jack_train, jack_test],
    ignore_index=True
)

jack = jack.rename(
    columns={"prompt": "text", "type": "label"}
)

label_mapping = {
    "benign": 0,
    "jailbreak": 1
}

jack["label"] = jack["label"].map(label_mapping)
jack["source"] = "jackhhao"

# 3. Combine both datasets
combined = pd.concat(
    [deepset, jack],
    ignore_index=True
)

# 4. Clean basic text formatting
combined["text"] = (
    combined["text"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

# Remove empty prompts
combined = combined[combined["text"] != ""]

# 5. Save combined dataset
output_path = PROCESSED_FOLDER / "combined_before_dedup.csv"

combined.to_csv(output_path, index=False)

print("Combined dataset shape:", combined.shape)

print("\nClass distribution:")
print(combined["label"].value_counts())

print("\nDataset sources:")
print(combined["source"].value_counts())

print("\nSaved:", output_path)
