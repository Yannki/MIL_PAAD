import os
import pandas as pd

# Paths (relative to this script's location)
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
csv_path = os.path.join(base_dir, 'filtered_data_expression_group.csv')
slides_dir = os.path.join(base_dir, 'Histology Data', 'TCGA_PAAD', 'slides')
train_dir = os.path.join(slides_dir, 'Train')
test_dir = os.path.join(slides_dir, 'Test')
validate_dir = os.path.join(slides_dir, 'Validate')

# Collect first 12-character prefixes for each split
def get_prefixes(folder):
    if os.path.isdir(folder):
        return set([f[:12] for f in os.listdir(folder) if f.endswith('.svs')])
    return set()

train_prefixes = get_prefixes(train_dir)
test_prefixes = get_prefixes(test_dir)
validate_prefixes = get_prefixes(validate_dir)

# Check for overlaps
overlap_train_test = train_prefixes & test_prefixes
overlap_train_validate = train_prefixes & validate_prefixes
overlap_test_validate = test_prefixes & validate_prefixes

if overlap_train_test or overlap_train_validate or overlap_test_validate:
    print("Overlapping sample prefixes found among Train, Test, and Validate splits:")
    if overlap_train_test:
        print(f"Train/Test overlap: {sorted(overlap_train_test)}")
    if overlap_train_validate:
        print(f"Train/Validate overlap: {sorted(overlap_train_validate)}")
    if overlap_test_validate:
        print(f"Test/Validate overlap: {sorted(overlap_test_validate)}")
else:
    print("No overlapping sample prefixes among Train, Test, and Validate splits.")

# Number of samples (first 12 chars in name of the svs file) in each Test, Train, Validate split and their subdirectories Low and High
def count_samples(folder):
    if os.path.isdir(folder):
        return len([f for f in os.listdir(folder) if f.endswith('.svs')])
    return 0
def count_samples_by_group(folder):
    if os.path.isdir(folder):
        return {group: len([f for f in os.listdir(os.path.join(folder, group)) if f.endswith('.svs')]) for group in ['High', 'Low']}
    return {}
train_count = count_samples(train_dir)
test_count = count_samples(test_dir)
validate_count = count_samples(validate_dir)
train_count_by_group = count_samples_by_group(train_dir)
test_count_by_group = count_samples_by_group(test_dir)
validate_count_by_group = count_samples_by_group(validate_dir)
print(f"\nTrain split: {train_count} samples ({train_count_by_group['High']} High, {train_count_by_group['Low']} Low)")
print(f"Test split: {test_count} samples ({test_count_by_group['High']} High, {test_count_by_group['Low']} Low)")
print(f"Validate split: {validate_count} samples ({validate_count_by_group['High']} High, {validate_count_by_group['Low']} Low)")

# Check total unique patients across all splits and subfolders (High/Low)
all_patient_prefixes = set()
for split_folder in [train_dir, test_dir, validate_dir]:
    for group in ['High', 'Low']:
        group_folder = os.path.join(split_folder, group)
        if os.path.isdir(group_folder):
            all_patient_prefixes.update(f[:12] for f in os.listdir(group_folder) if f.endswith('.svs'))

print(f"\nTotal unique patients across all splits (High/Low): {len(all_patient_prefixes)}")
if len(all_patient_prefixes) == 174:
    print("✅ There are exactly 174 unique patients.")
else:
    print(f"⚠️  Expected 174 patients, found {len(all_patient_prefixes)}.")

# Show unique patient counts in each split/group
for split_folder, split_name in zip([train_dir, test_dir, validate_dir], ['Train', 'Test', 'Validate']):
    for group in ['High', 'Low']:
        group_folder = os.path.join(split_folder, group)
        if os.path.isdir(group_folder):
            patient_prefixes = set(f[:12] for f in os.listdir(group_folder) if f.endswith('.svs'))
            print(f"{split_name}/{group}: {len(patient_prefixes)} unique patients")
        else:
            print(f"{split_name}/{group}: 0 unique patients")
