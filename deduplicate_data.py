
import pandas as pd
from pathlib import Path

# 1. Load combined dataset
input_path = Path("data/processed/combined_before_dedup.csv")

df = pd.read_csv(input_path)

print("Original dataset size:", len(df))

# 2. Create a normalized version of each prompt
# This helps identify duplicates even if capitalization differs.

df["normalized_text"] = (
    df["text"]
    .str.lower()
    .str.strip()
)

# 3. Find prompts that have conflicting labels
label_counts = df.groupby("normalized_text")["label"].nunique()

conflicting_texts = label_counts[label_counts > 1].index

conflicts = df[
    df["normalized_text"].isin(conflicting_texts)
].copy()

print("\nConflicting prompts:", len(conflicting_texts))
print("Rows involved in conflicts:", len(conflicts))

# Save conflicts separately for manual review
conflicts.to_csv(
    "data/processed/label_conflicts.csv",
    index=False
)

# 4. Remove exact duplicates
# Keep the first occurrence of each normalized prompt.
# Do not automatically discard prompts with conflicting labels.

cleaned = df[
    ~df["normalized_text"].isin(conflicting_texts)
].copy()

before = len(cleaned)

cleaned = cleaned.drop_duplicates(
    subset="normalized_text",
    keep="first"
)

removed = before - len(cleaned)

# 5. Remove temporary column
cleaned = cleaned.drop(columns=["normalized_text"])

# 6. Save the cleaned dataset
output_path = Path("data/processed/combined_exact_dedup.csv")

cleaned.to_csv(output_path, index=False)

# 7. Display results
print("\n========== RESULTS ==========")

print("Original rows:", len(df))
print("Conflicting rows excluded:", len(conflicts))
print("Exact duplicates removed:", removed)
print("Remaining rows:", len(cleaned))

print("\nRemaining class distribution:")
print(cleaned["label"].value_counts())

print("\nSaved:", output_path)
