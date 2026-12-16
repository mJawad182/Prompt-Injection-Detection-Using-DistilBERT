
import torch
from transformers import AutoModelForSequenceClassification

# 1. Check GPU availability
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# 2. Load our DistilBERT model
model = AutoModelForSequenceClassification.from_pretrained(
    "models/distilbert",
    num_labels=2
)

# 3. Move model to GPU
model.to(device)

# 4. Display model information
print("\n========== MODEL INFORMATION ==========")

print("Model loaded successfully!")
print("Device:", next(model.parameters()).device)

print("Number of labels:", model.config.num_labels)

print("\nClassification labels:")
print("0 = Benign")
print("1 = Malicious")

# 5. Count model parameters
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nTotal model parameters:", total_parameters)
