from datasets import load_dataset
import pandas as pd
import os

# 1. Download the dataset
dataset = load_dataset("dair-ai/emotion")

# 2. Concatenate train, validation, and test splits
dfs = []
for split in ['train', 'validation', 'test']:
    df = pd.DataFrame(dataset[split])
    dfs.append(df)
df_all = pd.concat(dfs, ignore_index=True)

# 3. Rename columns to match project standard
df_all = df_all.rename(columns={'text': 'text', 'label': 'label_id'})

# 4. Map numeric labels to string names
label_map = {i: label for i, label in enumerate(dataset['train'].features['label'].names)}
df_all['label'] = df_all['label_id'].map(label_map)

# 5. Select only the required columns
df_final = df_all[['text', 'label']]

# 6. Save in the expected CSV format
os.makedirs("data", exist_ok=True)
df_final.to_csv("data/emotions.csv", index=False)
print(f"Saved to data/emotions.csv with {len(df_final)} sentences!")