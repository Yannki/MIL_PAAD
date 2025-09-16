import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

# Configuration
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
csv_path = os.path.join(base_dir, 'filtered_data_expression_group.csv')
slides_dir = os.path.join(base_dir, 'Histology Data', 'TCGA_PAAD', 'slides')

# Load and filter the CSV file
df = pd.read_csv(csv_path)
study_id_filter = 'paad_tcga_pan_can_atlas_2018'
df_filtered = df[df['Study_ID'] == study_id_filter]
df_filtered = df_filtered[df_filtered['expression_group'].isin(['High', 'Low'])]

# Get unique sample prefixes and their labels
samples = df_filtered[['Sample_ID', 'expression_group']].copy()
samples['prefix'] = samples['Sample_ID'].str[:12]
samples = samples.drop_duplicates('prefix')

# Stratified split into train, validate, test (60/20/20)
train, temp = train_test_split(samples, test_size=0.4, stratify=samples['expression_group'], random_state=42)
validate, test = train_test_split(temp, test_size=0.5, stratify=temp['expression_group'], random_state=42)

splits = {
    'Train': train,
    'Validate': validate,
    'Test': test
}

# Create split/High and split/Low directories
for split in splits:
    for group in ['High', 'Low']:
        os.makedirs(os.path.join(slides_dir, split, group), exist_ok=True)

# Move .svs files into the correct split and group
for split_name, split_df in splits.items():
    prefix_to_group = dict(zip(split_df['prefix'], split_df['expression_group']))
    for filename in os.listdir(slides_dir):
        if filename.endswith('.svs'):
            prefix = filename[:12]
            group = prefix_to_group.get(prefix)
            if group:
                src = os.path.join(slides_dir, filename)
                dst = os.path.join(slides_dir, split_name, group, filename)
                if os.path.exists(src):  # Avoid moving twice
                    shutil.move(src, dst)
                    print(f"Moved {filename} to {split_name}/{group}")

# Check if all .svs files in each split/group include 'DX' in their name
for split in splits:
    for group in ['High', 'Low']:
        folder = os.path.join(slides_dir, split, group)
        if os.path.isdir(folder):
            svs_files = [f for f in os.listdir(folder) if f.endswith('.svs')]
            non_dx = [f for f in svs_files if 'DX' not in f]
            if non_dx:
                print(f"\n{split}/{group}: The following .svs files do NOT include 'DX' in their name:")
                for f in non_dx:
                    print(f)
            else:
                print(f"\nAll .svs files in {split}/{group} include 'DX' in their name.")