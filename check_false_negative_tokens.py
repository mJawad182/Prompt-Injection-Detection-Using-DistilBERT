
import pandas as pd
from transformers import AutoTokenizer

MODEL_PATH = "models/distilbert_best"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

false_negatives = pd.read_csv(
    "results/distilbert_false_negatives.csv"
)

print("========== TOKEN LENGTH ANALYSIS ==========")

for index, row in false_negatives.iterrows():

    text = str(row["text"])

    # Count all tokens without truncation
    full_tokens = tokenizer(
        text,
        truncation=False
    )["input_ids"]

    # Count tokens after applying our model limit
    limited_tokens = tokenizer(
        text,
        truncation=True,
        max_length=128
    )["input_ids"]

    print("\n" + "=" * 60)
    print("Prompt:", index)
    print("Full token count:", len(full_tokens))
    print("Tokens received by model:", len(limited_tokens))

    if len(full_tokens) > 128:
        print("WARNING: PROMPT WAS TRUNCATED!")
    else:
        print("Prompt fits within token limit.")

    # Display the ending of the original prompt
    print("\nOriginal ending:")
    print(text[-250:])

    # Display the ending of the text actually received
    print("\nEnding of tokens received by model:")
    print(
        tokenizer.decode(
            limited_tokens[-30:],
            skip_special_tokens=True
        )
    )
