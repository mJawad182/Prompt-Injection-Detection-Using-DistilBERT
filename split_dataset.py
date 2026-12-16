
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load grouped dataset
data = pd.read_csv("data/processed/prompts_with_groups.csv")

# First split: approximately 70% training, 30% temporary
splitter_1 = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

temp_indices = []

for fold_number, (train_idx, temp_idx) in enumerate(
    splitter_1.split(data, data["label"], data["group_id"])
):
    if fold_number < 3:
        temp_indices.extend(temp_idx)

# All rows not selected for temporary data become training data
temp_indices = set(temp_indices)

train_idx = [
    i for i in range(len(data))
    if i not in temp_indices
]

temp_idx = sorted(temp_indices)

train = data.iloc[train_idx].copy()
temp = data.iloc[temp_idx].copy()

# Second split: approximately half validation and half testing
splitter_2 = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

val_idx, test_idx = next(
    splitter_2.split(temp, temp["label"], temp["group_id"])
)

validation = temp.iloc[val_idx].copy()
test = temp.iloc[test_idx].copy()

# Save datasets
train.to_csv("data/processed/train.csv", index=False)
validation.to_csv("data/processed/validation.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

# Display results
print("\n========== DATASET SPLIT RESULTS ==========")

for name, df in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(f"\n{name} dataset")
    print("Total prompts:", len(df))
    print("Percentage:", round(len(df) / len(data) * 100, 2), "%")
    print("Label distribution:")
    print(df["label"].value_counts().sort_index())
    print("Class proportions:")
    print(df["label"].value_counts(normalize=True).round(3))

# Check group overlap
train_groups = set(train["group_id"])
val_groups = set(validation["group_id"])
test_groups = set(test["group_id"])

print("\n========== LEAKAGE CHECK ==========")
print("Training and validation overlap:", len(train_groups & val_groups))
print("Training and testing overlap:", len(train_groups & test_groups))
print("Validation and testing overlap:", len(val_groups & test_groups))

print("\nAll three datasets saved successfully!")
