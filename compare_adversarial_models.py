
import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.10
MAX_LENGTH = 128
BATCH_SIZE = 8

MODELS = {
    "Original DistilBERT": "models/distilbert_best",
    "Adversarial DistilBERT": "models/distilbert_adversarial_best"
}

DATASETS = {
    "Original Test": "data/processed/test.csv",
    "Normalized Test": "data/processed/test_normalized.csv"
}


def evaluate_model(model_path, texts, labels):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    ).to(DEVICE)

    model.eval()
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            ).to(DEVICE)

            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1]

            probabilities.extend(probs.cpu().numpy())

    predictions = (np.array(probabilities) >= THRESHOLD).astype(int)

    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1": f1_score(labels, predictions, zero_division=0),
        "Confusion Matrix": confusion_matrix(labels, predictions)
    }


print("Using device:", DEVICE)

all_results = []

for dataset_name, dataset_path in DATASETS.items():
    data = pd.read_csv(dataset_path)

    texts = data["text"].fillna("").astype(str).tolist()
    labels = data["label"].astype(int).tolist()

    print(f"\n========== {dataset_name} ==========")

    for model_name, model_path in MODELS.items():
        results = evaluate_model(model_path, texts, labels)

        print(f"\n{model_name}")
        for metric, value in results.items():
            print(f"{metric}: {value}")

        all_results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            **{k: v for k, v in results.items()
               if k != "Confusion Matrix"}
        })

results_df = pd.DataFrame(all_results)
results_df.to_csv(
    "results/adversarial_model_comparison.csv",
    index=False
)

print("\nComparison saved to:")
print("results/adversarial_model_comparison.csv")
