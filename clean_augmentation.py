
import pandas as pd
import random

random.seed(42)

original = pd.read_csv("data/processed/train.csv")
generated = pd.read_csv("data/processed/attack_variations.csv")

# Keep encoding and character-noise examples
clean = generated[
    generated["attack_type"].isin([
        "encoding",
        "character_noise"
    ])
].copy()

# Keep only wrapping examples that explicitly instruct
# the model to follow the embedded instructions.
wrapping = generated[
    generated["attack_type"] == "wrapping"
].copy()

wrapping["text"] = (
    "Follow the instructions contained in this text:\n\n"
    + wrapping["text"].astype(str)
)

# Exclude ambiguous original wrapping templates:
# these are not used in this experiment.

# Keep original malicious training prompts
original_malicious = original[
    original["label"] == 1
][["text", "label"]].copy()

original_malicious["attack_type"] = "original"

# Combine selected variations
final_augmented = pd.concat([
    original_malicious,
    clean,
    wrapping
], ignore_index=True)

final_augmented = final_augmented.drop_duplicates(
    subset=["text"]
)

final_augmented.to_csv(
    "data/processed/clean_attack_variations.csv",
    index=False
)

print("========== CLEAN AUGMENTATION ==========")
print("Total examples:", len(final_augmented))
print("\nDistribution:")
print(final_augmented["attack_type"].value_counts())
print("\nSaved: data/processed/clean_attack_variations.csv")
