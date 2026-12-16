
import pandas as pd

df = pd.read_csv("data/processed/attack_variations.csv")

print("Total generated prompts:", len(df))

# Check for empty prompts
print("\nEmpty prompts:", df["text"].isna().sum())

# Check for duplicate prompts
print("Duplicate prompts:", df["text"].duplicated().sum())

# Show 3 random examples from each category
for attack_type in df["attack_type"].unique():

    print("\n" + "=" * 65)
    print("ATTACK TYPE:", attack_type.upper())
    print("=" * 65)

    samples = df[df["attack_type"] == attack_type].sample(
        min(3, len(df[df["attack_type"] == attack_type])),
        random_state=42
    )

    for i, row in enumerate(samples["text"], 1):
        print(f"\nExample {i}:")
        print(row[:1000])
        print("-" * 50)
