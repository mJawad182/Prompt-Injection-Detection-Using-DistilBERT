
import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Create output folder
output_folder = Path("data/features")
output_folder.mkdir(parents=True, exist_ok=True)

# Load datasets
train = pd.read_csv("data/processed/train.csv")
validation = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

# Separate text and labels
X_train_text = train["text"]
X_val_text = validation["text"]
X_test_text = test["text"]

y_train = train["label"]
y_val = validation["label"]
y_test = test["label"]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=20000
)

# Fit only on training data
X_train = vectorizer.fit_transform(X_train_text)

# Transform validation and testing data
X_val = vectorizer.transform(X_val_text)
X_test = vectorizer.transform(X_test_text)

# Save feature matrices
save_npz(output_folder / "X_train.npz", X_train)
save_npz(output_folder / "X_validation.npz", X_val)
save_npz(output_folder / "X_test.npz", X_test)

# Save labels
y_train.to_csv(output_folder / "y_train.csv", index=False)
y_val.to_csv(output_folder / "y_validation.csv", index=False)
y_test.to_csv(output_folder / "y_test.csv", index=False)

# Save fitted vectorizer
joblib.dump(vectorizer, output_folder / "tfidf_vectorizer.pkl")

print("TF-IDF features saved successfully!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))
