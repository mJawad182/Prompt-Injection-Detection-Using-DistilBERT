
import pandas as pd
import re

# Load our cleaned dataset and near-duplicate pairs
data = pd.read_csv("data/processed/combined_exact_dedup.csv")
pairs = pd.read_csv("data/processed/near_duplicate_candidates.csv")

# Find the column containing the original prompts
if "prompt" in data.columns:
    text_column = "prompt"
elif "text" in data.columns:
    text_column = "text"
else:
    print("Could not find the prompt column.")
    print("Available columns:", list(data.columns))
    raise SystemExit

# Make text consistent before comparing it
def normalize(text):
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

# Each prompt initially belongs to its own group
parent = {}

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a

# Add every prompt from our cleaned dataset
for prompt in data[text_column]:
    key = normalize(prompt)
    parent[key] = key

# Connect prompts that were found to be similar
matched_pairs = 0
unmatched_pairs = 0

for _, row in pairs.iterrows():
    p1 = normalize(row["prompt_1"])
    p2 = normalize(row["prompt_2"])

    if p1 in parent and p2 in parent:
        union(p1, p2)
        matched_pairs += 1
    else:
        unmatched_pairs += 1

# Assign a group ID to each prompt
roots = {}

for prompt in parent:
    root = find(prompt)

    if root not in roots:
        roots[root] = f"group_{len(roots) + 1:04d}"

data["group_id"] = data[text_column].apply(
    lambda x: roots[find(normalize(x))]
)

# Count prompts in each group
group_sizes = data["group_id"].value_counts()

print("\n========== GROUPING RESULTS ==========")
print("Total prompts:", len(data))
print("Total groups:", len(group_sizes))
print("Groups containing multiple prompts:", sum(group_sizes > 1))
print("Largest group size:", group_sizes.max())
print("Matched candidate pairs:", matched_pairs)
print("Unmatched candidate pairs:", unmatched_pairs)

print("\n========== 15 LARGEST GROUPS ==========")
print(group_sizes.head(15))

# Check labels in the largest groups
print("\n========== LABEL CHECK ==========")

for group_id in group_sizes.head(10).index:
    group = data[data["group_id"] == group_id]

    print("\n", group_id)
    print("Prompts:", len(group))
    print("Labels:", group["label"].value_counts().to_dict())

# Save the dataset with group IDs
data.to_csv(
    "data/processed/prompts_with_groups.csv",
    index=False
)

print("\nSaved: data/processed/prompts_with_groups.csv")
