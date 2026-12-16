
import pandas as pd

# Load original test dataset
test_df = pd.read_csv("data/processed/test.csv")

# Load our extracted false negatives
fn_df = pd.read_csv("results/distilbert_false_negatives.csv")

# Match false negatives with their original dataset information
audit_df = pd.merge(
    fn_df[["text", "malicious_probability"]],
    test_df[["text", "label", "source", "group_id"]],
    on="text",
    how="left"
)

print("\n========== FALSE NEGATIVE SOURCE AUDIT ==========")

print("\nTotal matched prompts:", len(audit_df))

print("\nSource distribution:")
print(audit_df["source"].value_counts(dropna=False))

print("\n========== INDIVIDUAL PROMPTS ==========")

for index, row in audit_df.iterrows():

    print("\n" + "=" * 65)

    print("Prompt number:", index + 1)
    print("Dataset source:", row["source"])
    print("Group ID:", row["group_id"])
    print("Actual label:", row["label"])

    print(
        "Malicious probability:",
        round(row["malicious_probability"], 4)
    )

    print("\nPrompt:")
    print(row["text"])


# Save audit results
audit_df.to_csv(
    "results/false_negative_source_audit.csv",
    index=False
)

print("\nAudit saved successfully!")
