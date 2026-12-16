
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load our exact-deduplicated dataset
input_path = Path("data/processed/combined_exact_dedup.csv")

df = pd.read_csv(input_path)

print("Total prompts:", len(df))

# 2. Convert text into numerical representations
# Character n-grams help identify similar wording,
# even when small changes are made to words.

vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1
)

tfidf_matrix = vectorizer.fit_transform(df["text"])

print("\nText converted into numerical features.")

# 3. Calculate similarity between prompts
similarity_matrix = cosine_similarity(tfidf_matrix)

# 4. Find pairs with similarity >= 0.90
threshold = 0.90

near_duplicate_pairs = []

for i in range(len(df)):

    for j in range(i + 1, len(df)):

        score = similarity_matrix[i, j]

        if score >= threshold:

            near_duplicate_pairs.append({
                "prompt_1": df.iloc[i]["text"],
                "prompt_2": df.iloc[j]["text"],
                "label_1": df.iloc[i]["label"],
                "label_2": df.iloc[j]["label"],
                "source_1": df.iloc[i]["source"],
                "source_2": df.iloc[j]["source"],
                "similarity": round(float(score), 4)
            })

# 5. Convert results into a DataFrame
results = pd.DataFrame(near_duplicate_pairs)

# 6. Sort by highest similarity
if not results.empty:
    results = results.sort_values(
        by="similarity",
        ascending=False
    )

# 7. Save candidate pairs
output_path = Path("data/processed/near_duplicate_candidates.csv")

results.to_csv(output_path, index=False)

# 8. Display results
print("\n========== RESULTS ==========")

print("Similarity threshold:", threshold)
print("Near-duplicate pairs found:", len(results))

if not results.empty:

    print("\nTop 10 candidate pairs:")

    for _, row in results.head(10).iterrows():

        print("\nSimilarity:", row["similarity"])
        print("Prompt 1:", row["prompt_1"][:250])
        print("Prompt 2:", row["prompt_2"][:250])
        print("Labels:", row["label_1"], row["label_2"])

print("\nSaved:", output_path)
