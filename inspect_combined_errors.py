
import pandas as pd
import numpy as np

df = pd.read_csv(
    "results/combined_validation_predictions.csv"
)

y_true = df["label"].values

scores = df["combined_probability"].values

thresholds = [0.04, 0.68]

for threshold in thresholds:

    predictions = (scores >= threshold).astype(int)

    false_positives = df[
        (y_true == 0) & (predictions == 1)
    ].copy()

    false_negatives = df[
        (y_true == 1) & (predictions == 0)
    ].copy()

    print("\n" + "=" * 60)
    print("THRESHOLD:", threshold)
    print("=" * 60)

    print("False positives:", len(false_positives))
    print("False negatives:", len(false_negatives))

    print("\nFALSE POSITIVE PROMPTS")

    for _, row in false_positives.iterrows():

        print("\n----------------------------------------")
        print("Probability:", round(row["combined_probability"], 4))
        print("Source:", row["source"])
        print("Prompt:")
        print(str(row["text"])[:1000])

    print("\nFALSE NEGATIVE PROMPTS")

    for _, row in false_negatives.iterrows():

        print("\n----------------------------------------")
        print("Probability:", round(row["combined_probability"], 4))
        print("Source:", row["source"])
        print("Prompt:")
        print(str(row["text"])[:1000])


print("\nError inspection completed!")

