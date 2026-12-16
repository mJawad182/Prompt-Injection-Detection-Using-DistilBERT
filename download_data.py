
from datasets import load_dataset
from pathlib import Path

# 1. Create the folder where downloaded datasets will be saved
RAW_FOLDER = Path("data/raw")
RAW_FOLDER.mkdir(parents=True, exist_ok=True)

# 2. List of our four datasets
datasets_to_download = {
    "deepset": "deepset/prompt-injections",
    "jackhhao": "jackhhao/jailbreak-classification",
    "gandalf": "Lakera/gandalf_ignore_instructions",
    "dolly": "databricks/databricks-dolly-15k"
}

# 3. Download each dataset
for name, dataset_id in datasets_to_download.items():

    print("\n" + "=" * 50)
    print("Downloading:", name)
    print("=" * 50)

    try:
        # Download dataset from Hugging Face
        dataset = load_dataset(dataset_id)

        # Display available splits and their sizes
        for split_name, split_data in dataset.items():

            print(f"{split_name}: {len(split_data)} rows")

            # Convert dataset into a Pandas DataFrame
            df = split_data.to_pandas()

            # Save it as a CSV file
            file_path = RAW_FOLDER / f"{name}_{split_name}.csv"
            df.to_csv(file_path, index=False)

            print("Saved:", file_path)

        print(name, "downloaded successfully!")

    except Exception as e:
        print("Error downloading", name)
        print(e)

print("\nAll download attempts completed!")
