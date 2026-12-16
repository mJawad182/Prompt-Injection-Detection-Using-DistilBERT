
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Create folder for graphs
os.makedirs("results/graphs", exist_ok=True)

# --------------------------------------------------
# GRAPH 1: Main model performance comparison
# --------------------------------------------------

comparison = pd.read_csv("results/adversarial_model_comparison.csv")

# Prefer original test results if available
original_rows = comparison[
    comparison["Dataset"].astype(str).str.contains("original", case=False)
]

if not original_rows.empty:
    comparison = original_rows.copy()
else:
    comparison = comparison.drop_duplicates(subset=["Model"])

comparison = comparison.drop_duplicates(subset=["Model"])

# Add ProtectAI results
protectai = pd.read_csv("results/protectai_predictions.csv")

protectai_metrics = {
    "Model": "ProtectAI",
    "Accuracy": accuracy_score(
        protectai["true_label"], protectai["predicted_label"]
    ),
    "Precision": precision_score(
        protectai["true_label"], protectai["predicted_label"], zero_division=0
    ),
    "Recall": recall_score(
        protectai["true_label"], protectai["predicted_label"], zero_division=0
    ),
    "F1": f1_score(
        protectai["true_label"], protectai["predicted_label"], zero_division=0
    )
}

comparison = pd.concat(
    [comparison[["Model", "Accuracy", "Precision", "Recall", "F1"]],
     pd.DataFrame([protectai_metrics])],
    ignore_index=True
)

comparison = comparison.set_index("Model")
comparison.plot(kind="bar", figsize=(10, 6))

plt.title("Main Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("results/graphs/main_model_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 2: Detection rate by attack family
# --------------------------------------------------

robustness = pd.read_csv("results/robustness_predictions.csv")

attack_rates = (
    robustness.groupby("attack_family")["detected"]
    .mean()
    .sort_values(ascending=False)
)

attack_rates.plot(kind="bar", figsize=(9, 5))

plt.title("Detection Rate by Attack Family")
plt.ylabel("Detection Rate")
plt.ylim(0, 1.05)
plt.xlabel("Attack Family")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("results/graphs/attack_family_detection.png", dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 3: Indirect injection model comparison
# --------------------------------------------------

indirect = pd.read_csv("results/indirect_injection_results.csv")

indirect_metrics = []

for model, group in indirect.groupby("model"):
    indirect_metrics.append({
        "Model": model,
        "Accuracy": accuracy_score(
            group["true_label"], group["predicted_label"]
        ),
        "Precision": precision_score(
            group["true_label"], group["predicted_label"], zero_division=0
        ),
        "Recall": recall_score(
            group["true_label"], group["predicted_label"], zero_division=0
        ),
        "F1": f1_score(
            group["true_label"], group["predicted_label"], zero_division=0
        )
    })

indirect_metrics = pd.DataFrame(indirect_metrics).set_index("Model")
indirect_metrics.plot(kind="bar", figsize=(9, 5))

plt.title("Indirect Prompt Injection: Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("results/graphs/indirect_injection_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# GRAPH 4: Indirect injection detection by source type
# --------------------------------------------------

# Use only malicious examples when calculating detection rate
malicious = indirect[indirect["true_label"] == 1]

source_rates = malicious.pivot_table(
    index="source_type",
    columns="model",
    values="predicted_label",
    aggfunc="mean"
)

source_rates.plot(kind="bar", figsize=(10, 6))

plt.title("Indirect Injection Detection by Source Type")
plt.ylabel("Malicious Detection Rate")
plt.ylim(0, 1.05)
plt.xlabel("Source Type")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("results/graphs/source_type_detection.png", dpi=300)
plt.close()


# --------------------------------------------------
# FINISHED
# --------------------------------------------------

print("\n========== GRAPHS GENERATED ==========")

for file in os.listdir("results/graphs"):
    print("Saved:", file)

print("\nAll graphs are in: results/graphs/")
