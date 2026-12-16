
import pandas as pd
import os

for file in os.listdir("results"):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join("results", file))
        print(f"\n{file}")
        print(df.columns.tolist())
