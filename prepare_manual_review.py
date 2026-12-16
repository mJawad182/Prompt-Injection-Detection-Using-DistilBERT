
import pandas as pd

# Load the 14 false negatives
df = pd.read_csv(
    "results/false_negative_source_audit.csv"
)

# Add columns for manual review
df["manual_category"] = ""
df["reviewed_label"] = ""
df["review_notes"] = ""

# Save a separate review file
df.to_csv(
    "results/manual_false_negative_review.csv",
    index=False
)

print("Manual review file created successfully!")

print("\nTotal prompts:", len(df))

print("\nFile location:")
print("results/manual_false_negative_review.csv")

print("\nColumns available for review:")
print("1. manual_category")
print("2. reviewed_label")
print("3. review_notes")
