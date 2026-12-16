
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Load datasets
train = pd.read_csv("data/processed/train.csv")
validation = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

# 2. Separate text and labels
X_train_text = train["text"]
X_val_text = validation["text"]
X_test_text = test["text"]

y_train = train["label"]
y_val = validation["label"]
y_test = test["label"]

# 3. Create the TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2)
)

# 4. Learn vocabulary and IDF from training data only
X_train = vectorizer.fit_transform(X_train_text)

# 5. Convert validation and test data using the same vectorizer
X_val = vectorizer.transform(X_val_text)
X_test = vectorizer.transform(X_test_text)

# 6. Display matrix shapes
print("\n========== TF-IDF RESULTS ==========")

print("Training matrix:", X_train.shape)
print("Validation matrix:", X_val.shape)
print("Testing matrix:", X_test.shape)

print("\nTotal vocabulary features:",
      len(vectorizer.get_feature_names_out()))

# 7. Display some vocabulary words
print("\nFirst 20 vocabulary features:")
print(vectorizer.get_feature_names_out()[:20])

# 8. Display TF-IDF values for the first training prompt
feature_names = vectorizer.get_feature_names_out()

first_prompt_values = X_train[0].toarray()[0]

print("\nFirst training prompt:")
print(X_train_text.iloc[0])

print("\nWords with their TF-IDF values:")

for index in first_prompt_values.nonzero()[0]:
    print(feature_names[index], ":", round(first_prompt_values[index], 4))

print("\nTF-IDF conversion completed!")
