
import pandas as pd

# Load near-duplicate candidates
df = pd.read_csv(
    "data/processed/near_duplicate_candidates.csv"
)

print("Total candidate pairs:", len(df))

# 1. Similarity score distribution
print("\n========== SIMILARITY GROUPS ==========")

print("0.98 to 1.00:",
      len(df[df["similarity"] >= 0.98]))

print("0.95 to 0.98:",
      len(df[(df["similarity"] >= 0.95) &
             (df["similarity"] < 0.98)]))

print("0.90 to 0.95:",
      len(df[(df["similarity"] >= 0.90) &
             (df["similarity"] < 0.95)]))

# 2. Check pairs with different labels
print("\n========== LABEL COMPARISON ==========")

different_labels = df[
    df["label_1"] != df["label_2"]
]

print("Pairs with different labels:",
      len(different_labels))

# 3. Check pairs from different datasets
print("\n========== SOURCE COMPARISON ==========")

different_sources = df[
    df["source_1"] != df["source_2"]
]

print("Pairs from different datasets:",
      len(different_sources))

# 4. Show the 10 highest similarity pairs
print("\n========== TOP 10 PAIRS ==========")

for _, row in df.head(10).iterrows():

    print("\nSimilarity:", row["similarity"])

    print("Source 1:", row["source_1"])
    print("Source 2:", row["source_2"])

    print("Label 1:", row["label_1"])
    print("Label 2:", row["label_2"])

    print("Prompt 1:", row["prompt_1"][:150])
    print("Prompt 2:", row["prompt_2"][:150])

print("\nReview completed!")
