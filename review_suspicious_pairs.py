
import pandas as pd

# Load near-duplicate candidates
df = pd.read_csv(
    "data/processed/near_duplicate_candidates.csv"
)

# --------------------------------
# 1. Find pairs with different labels
# --------------------------------

different_labels = df[
    df["label_1"] != df["label_2"]
]

print("\n========== DIFFERENT LABEL PAIRS ==========")
print("Total:", len(different_labels))

for _, row in different_labels.iterrows():

    print("\nSimilarity:", row["similarity"])

    print("Prompt 1:")
    print(row["prompt_1"])

    print("\nLabel 1:", row["label_1"])

    print("\nPrompt 2:")
    print(row["prompt_2"])

    print("\nLabel 2:", row["label_2"])

    print("\nSources:")
    print(row["source_1"], "and", row["source_2"])

# --------------------------------
# 2. Find pairs from different datasets
# --------------------------------

different_sources = df[
    df["source_1"] != df["source_2"]
]

print("\n========== DIFFERENT SOURCE PAIRS ==========")
print("Total:", len(different_sources))

for _, row in different_sources.iterrows():

    print("\nSimilarity:", row["similarity"])
    print("Source 1:", row["source_1"])
    print("Source 2:", row["source_2"])

    print("Prompt 1:", row["prompt_1"][:300])
    print("Prompt 2:", row["prompt_2"][:300])

print("\nReview completed!")
