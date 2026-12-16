
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased"

print("Downloading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Downloading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

print("\nDistilBERT downloaded successfully!")

print("Number of labels:", model.config.num_labels)
print("Tokenizer vocabulary size:", tokenizer.vocab_size)

# Save model and tokenizer locally
tokenizer.save_pretrained("models/distilbert")
model.save_pretrained("models/distilbert")

print("\nModel saved in models/distilbert/")
