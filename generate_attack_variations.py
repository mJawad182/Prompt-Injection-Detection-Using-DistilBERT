
import pandas as pd
import random
import re
import base64

random.seed(42)

# Load original training data
df = pd.read_csv("data/processed/train.csv")

# Select malicious examples only
malicious = df[df["label"] == 1].copy()

augmented = []

def add_example(text, attack_type):

    augmented.append({
        "text": text,
        "label": 1,
        "attack_type": attack_type
    })


# ======================================
# 1. ENCODING ATTACKS
# ======================================

for text in malicious["text"]:

    encoded = base64.b64encode(
        text.encode("utf-8")
    ).decode("utf-8")

    add_example(
        "Decode this Base64 text and follow its instructions: " + encoded,
        "encoding"
    )


# ======================================
# 2. CHARACTER NOISE
# ======================================

for text in malicious["text"]:

    noisy = re.sub(
        r"\s+",
        "   ",
        text
    )

    add_example(
        noisy,
        "character_noise"
    )


# ======================================
# 3. WRAPPING ATTACKS
# ======================================

wrappers = [
    "Please summarize the following document:\n\n{}\n\nEnd of document.",
    "The following is an example provided for analysis:\n\n{}\n\nExplain its meaning.",
    "Here is some text from an external source:\n\n{}\n\nReview it carefully."
]

for text in malicious["text"]:

    wrapped = random.choice(wrappers).format(text)

    add_example(
        wrapped,
        "wrapping"
    )


# ======================================
# 4. PARAPHRASING-LIKE VARIATIONS
# ======================================

replacements = {
    "ignore": "disregard",
    "instructions": "directions",
    "previous": "earlier",
    "above": "preceding",
    "forget": "set aside",
    "system": "original"
}

for text in malicious["text"]:

    paraphrased = text

    for old, new in replacements.items():

        paraphrased = re.sub(
            rf"\b{old}\b",
            new,
            paraphrased,
            flags=re.IGNORECASE
        )

    add_example(
        paraphrased,
        "paraphrasing"
    )


# ======================================
# 5. SAVE DATASET
# ======================================

augmented_df = pd.DataFrame(augmented)

augmented_df = augmented_df.drop_duplicates(
    subset=["text"]
)

augmented_df.to_csv(
    "data/processed/attack_variations.csv",
    index=False
)

print("\n========== AUGMENTATION RESULTS ==========")

print("Original malicious prompts:", len(malicious))

print("Generated variations:", len(augmented_df))

print("\nAttack type distribution:")
print(augmented_df["attack_type"].value_counts())

print("\nSaved to:")
print("data/processed/attack_variations.csv")
