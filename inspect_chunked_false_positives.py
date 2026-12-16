
import pandas as pd

df = pd.read_csv(
    "results/chunked_validation_results.csv"
)

# False positive:
# Actual label = 0 (Benign)
# Predicted label = 1 (Malicious)

false_positives = df[
    (df["label"] == 0) &
    (df["chunked_prediction"] == 1)
].copy()

false_positives = false_positives.sort_values(
    by="chunked_malicious_probability",
    ascending=False
)

print("Total false positives:", len(false_positives))

print("\n========== FALSE POSITIVE PROMPTS ==========")

for index, row in false_positives.iterrows():

    print("\n" + "=" * 60)

    print("Prompt ID:", index)

    print(
        "Malicious probability:",
        round(row["chunked_malicious_probability"], 4)
    )

    print("Source:", row["source"])

    print("\nPrompt:")
    print(row["text"])

# Save for manual inspection
false_positives.to_csv(
    "results/chunked_false_positives.csv",
    index=False
)

print("\nSaved to results/chunked_false_positives.csv")
