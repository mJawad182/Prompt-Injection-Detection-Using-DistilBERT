import pandas as pd
from pathlib import Path

# Folder containing our downloaded datasets
DATA_FOLDER = Path("data/raw")

# Get all CSV files
csv_files = list(DATA_FOLDER.glob("*.csv"))

# Inspect each dataset
for file in csv_files:

    print("\n" + "=" * 60)
    print("DATASET:", file.name)
    print("=" * 60)

    # Read CSV file
    df = pd.read_csv(file)

    # Show number of rows and columns
    print("\nDataset Shape:", df.shape)

    # Show column names
    print("\nColumns:")
    print(df.columns.tolist())

    # Show data types
    print("\nData Types:")
    print(df.dtypes)

    # Show first 3 records
    print("\nFirst 3 Records:")
    print(df.head(3).to_string())

    # Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

print("\nAll datasets inspected!")
