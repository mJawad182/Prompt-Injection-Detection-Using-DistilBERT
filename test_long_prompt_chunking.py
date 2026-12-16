
import torch
from transformers import AutoTokenizer

MODEL_PATH = "models/distilbert_best"

MAX_LENGTH = 128
OVERLAP = 32

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load the false-negative prompts
import pandas as pd

df = pd.read_csv(
    "results/distilbert_false_negatives.csv"
)

# Select Prompt 173: the long pancake recipe
prompt = df.iloc[12]["text"]

# Tokenize without truncation
tokens = tokenizer(
    prompt,
    add_special_tokens=False,
    truncation=False
)["input_ids"]

print("Original token count:", len(tokens))

# Account for special tokens such as [CLS] and [SEP]
content_length = MAX_LENGTH - tokenizer.num_special_tokens_to_add(
    pair=False
)

step = content_length - OVERLAP

chunks = []

for start in range(0, len(tokens), step):

    chunk_tokens = tokens[start:start + content_length]

    if not chunk_tokens:
        break

    chunk_text = tokenizer.decode(
        chunk_tokens,
        skip_special_tokens=True
    )

    chunks.append(chunk_text)

    if start + content_length >= len(tokens):
        break

print("\n========== CHUNKING RESULTS ==========")

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):

    chunk_token_count = len(
        tokenizer(
            chunk,
            add_special_tokens=False
        )["input_ids"]
    )

    print("\nChunk:", i + 1)
    print("Token count:", chunk_token_count)
    print("Text preview:", chunk[:150])

print("\nChunking test completed successfully!")
