import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

# Configuration
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)), '..')
csv_path = os.path.join(base_dir, 'filtered_data_expression_group.csv')
slides_dir = os.path.join(base_dir, 'Histology Data', 'TCGA_PAAD', 'slides')

# Load and filter the CSV file for survival data
survival_df = pd.read_csv(csv_path)
study_id_filter = 'paad_tcga_pan_can_atlas_2018'
survival_df = survival_df[survival_df['Study_ID'] == study_id_filter]
survival_df = survival_df[survival_df['expression_group'].isin(['High', 'Low'])]

# Prepare survival data
survival_data = survival_df[['Sample_ID', 'OS_years', 'Overall_survival_status']].copy()
survival_data['case_id'] = survival_data['Sample_ID'].str[:12]
survival_data = survival_data.drop_duplicates('case_id')
survival_data = survival_data[['case_id', 'OS_years', 'Overall_survival_status']]
survival_data = survival_data.rename(columns={'Overall_survival_status': 'OS_event'})

# Get unique sample prefixes and their labels
samples = survival_df[['Sample_ID', 'expression_group']].copy()
samples['case_id'] = samples['Sample_ID'].str[:12]
samples = samples.drop('Sample_ID', axis=1)
samples = samples.drop_duplicates('case_id')
samples = samples.rename(columns={'expression_group': 'label'})

# Stratified split into train, validate, test (60/20/20)
train, temp = train_test_split(samples, test_size=0.4, stratify=samples['label'], random_state=42)
validate, test = train_test_split(temp, test_size=0.5, stratify=temp['label'], random_state=42)

train['split'] = 'Train'
validate['split'] = 'Validate'
test['split'] = 'Test'

# Combine all splits for metadata
all_samples = pd.concat([train, validate, test], ignore_index=True)

# Create split/High and split/Low directories
for split in ['Train', 'Validate', 'Test']:
    for group in ['High', 'Low']:
        os.makedirs(os.path.join(slides_dir, split, group), exist_ok=True)

# Move .svs files into the correct split and group
split_dfs = {'Train': train, 'Validate': validate, 'Test': test}
for split_name, split_df in split_dfs.items():
    case_id_to_group = dict(zip(split_df['case_id'], split_df['label']))
    for filename in os.listdir(slides_dir):
        if filename.endswith('.svs'):
            case_id = filename[:12]
            group = case_id_to_group.get(case_id)
            if group:
                src = os.path.join(slides_dir, filename)
                dst = os.path.join(slides_dir, split_name, group, filename)
                if os.path.exists(src) and not os.path.exists(dst):  # Avoid moving twice
                    shutil.move(src, dst)
                    print(f"Moved {filename} to {split_name}/{group}")

# Create the final metadata DataFrame
final_metadata = []
for split_name in ['Train', 'Validate', 'Test']:
    for group in ['High', 'Low']:
        folder_path = os.path.join(slides_dir, split_name, group)
        if os.path.exists(folder_path):
            for filename in os.listdir(folder_path):
                if filename.endswith('.svs'):
                    case_id = filename[:12]
                    slide_path = os.path.join(slides_dir, split_name, group, filename)
                    
                    # Get absolute path on Windows format (like in Oscar's file)
                    abs_path = os.path.abspath(slide_path)
                    
                    # Try to find survival data for this case_id
                    survival_row = survival_data[survival_data['case_id'] == case_id]
                    os_years = None
                    os_event = None
                    
                    if not survival_row.empty:
                        os_years = survival_row.iloc[0]['OS_years']
                        os_event = survival_row.iloc[0]['OS_event']
                    
                    final_metadata.append({
                        'case_id': case_id,
                        'slide_path': slide_path,  # Keep as relative path
                        'label': group,
                        'OS_years': os_years,
                        'OS_event': os_event
                    })

# Convert to DataFrame
metadata_df = pd.DataFrame(final_metadata)

# Also save a version with relative paths
standard_output_path = os.path.join(base_dir, 'metadata_with_survival.csv')
metadata_df.to_csv(standard_output_path, index=False)
print(f"Standard metadata saved to {standard_output_path}")

# Check if all .svs files in each split/group include 'DX' in their name
for split in ['Train', 'Validate', 'Test']:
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