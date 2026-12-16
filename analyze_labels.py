
import pandas as pd
from pathlib import Path

DATA_FOLDER = Path("data/raw")

# Files containing classification labels
files = [
    "deepset_train.csv",
    "deepset_test.csv",
    "jackhhao_train.csv",
    "jackhhao_test.csv"
]

for filename in files:

    print("\n" + "=" * 50)
    print("FILE:", filename)
    print("=" * 50)

    df = pd.read_csv(DATA_FOLDER / filename)

    # Find the label column
    if "label" in df.columns:
        label_column = "label"

    elif "type" in df.columns:
        label_column = "type"

    else:
        print("No classification label found!")
        continue

    # Count each class
    print("\nClass Distribution:")
    print(df[label_column].value_counts())

    # Calculate percentages
    print("\nClass Percentages:")
    print(
        df[label_column]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

# Inspect Dolly categories
print("\n" + "=" * 50)
print("DOLLY CATEGORIES")
print("=" * 50)

dolly = pd.read_csv(DATA_FOLDER / "dolly_train.csv")

print(dolly["category"].value_counts())

print("\nLabel analysis completed!")
