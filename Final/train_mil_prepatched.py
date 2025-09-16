# train_mil_prepatched.py
import os
import sys
import time
import random
import gc
import io
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, PngImagePlugin
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
import yagmail
from transformers import AutoImageProcessor, AutoModel
import torch.multiprocessing as mp
import matplotlib.pyplot as plt # <--- MODIFICATION: Import matplotlib

# --- MODIFICATION: Increase Pillow's limits for PNG text chunks ---
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024
# PngImagePlugin.MAX_TEXT_MEMORY = PngImagePlugin.MAX_TEXT_CHUNK * 10

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
CONFIG = {
    "PATCH_DIR_ROOT": r'F:\TCGA_PAAD_Patches',
    "RESULTS_DIR": 'mil_paad_OwkinPhikon_PrePatched_Run2_HP_Tuned', # Updated for new run
    "LOG_FILE": "training_log_OwkinPhikon_PrePatched_HP_Tuned.txt", # Updated for new run
    "FOUNDATION_MODEL_NAME": "owkin/phikon",
    "PATCH_SIZE": 256,
    "FM_EXPECTED_INPUT_SIZE": 224,
    "NUM_PATCHES": 128,
    "FEATURE_DIM": 384, # Will be updated
    "HIDDEN_DIM_ATTENTION": 128,
    "DROPOUT_CLASSIFIER": 0.3, # <--- MODIFICATION: HP Tuned
    "NUM_FOLDS": 5,
    "BATCH_SIZE": 1,
    "LEARNING_RATE": 3e-5, # <--- MODIFICATION: HP Tuned
    "WEIGHT_DECAY": 5e-5,
    "EPOCHS": 50,
    "PATIENCE": 15, # <--- MODIFICATION: HP Tuned
    "MIN_DELTA_EARLY_STOP": 0.001,
    "FREEZE_BACKBONE_EPOCHS": 5, # <--- MODIFICATION: HP Tuned
    "BACKBONE_LR_FACTOR": 0.1,
    "NUM_WORKERS_TRAIN": 1,
    "NUM_WORKERS_VAL": 0,
    "SEED": 42,
    "ENABLE_EMAIL_NOTIFICATIONS": False,
    "SENDER_EMAIL": os.environ.get("MY_EMAIL_ADDRESS"),
    "SENDER_EMAIL_PASSWORD": os.environ.get("MY_EMAIL_PASSWORD"),
    "RECEIVER_EMAIL": "your_actual_email@example.com",
    "PREDICTION_THRESHOLD": 0.5,
    "PROBLEM_SLIDES_EXCLUDE_LIST": [],
    "VALID_PATCH_EXTENSIONS": ['.png', '.jpg', '.jpeg', '.tif', '.tiff']
}

# --- Create results directory early ---
if not os.path.exists(CONFIG['RESULTS_DIR']):
    try:
        os.makedirs(CONFIG['RESULTS_DIR'], exist_ok=True)
    except OSError as e:
        print(f"FATAL: Could not create results directory {CONFIG['RESULTS_DIR']}: {e}")
        sys.exit(1)

log_path = os.path.join(CONFIG['RESULTS_DIR'], CONFIG['LOG_FILE'])

# ==============================================================================
# LOGGER FUNCTION
# ==============================================================================
def logger(message):
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    log_message = f"{timestamp} - {message}"
    print(log_message)
    try:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(log_message + "\n")
    except Exception as e_log:
        print(f"{timestamp} - !!! LOGGER ERROR: Could not write to {log_path}: {e_log} !!!")
        print(f"{timestamp} - !!! Original message: {message} !!!")

# ==============================================================================
# 2. DEVICE SETUP
# ==============================================================================
DEVICE = None
def setup_device():
    global DEVICE
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda:0")
        logger(f"CUDA selected. Device: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        DEVICE = torch.device("cpu")
        logger("No CUDA device found. Training will run on CPU (slow).")
    logger(f"Using device: {DEVICE}")
    return DEVICE

# ==============================================================================
# 3. REPRODUCIBILITY
# ==============================================================================
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    logger(f"Random seed set to {seed}")

# ==============================================================================
# 4. LOAD AND PREPARE METADATA (FROM PATCH FOLDERS)
# ==============================================================================
def load_and_prepare_metadata(config):
    patch_dir_root = config["PATCH_DIR_ROOT"]
    logger(f"Scanning for patch folders in: {patch_dir_root}")
    slide_data = []
    
    if not os.path.isdir(patch_dir_root):
        logger(f"METADATA ERROR: Patch directory root '{patch_dir_root}' not found or not a directory.")
        return pd.DataFrame()

    for folder_name in os.listdir(patch_dir_root):
        folder_path = os.path.join(patch_dir_root, folder_name)
        if os.path.isdir(folder_path):
            label = None
            slide_id_part = None
            folder_name_upper = folder_name.upper()
            
            if folder_name_upper.endswith("_HIGH"):
                label = "HIGH"
                slide_id_part = folder_name[:-5]
            elif folder_name_upper.endswith("_LOW"):
                label = "LOW"
                slide_id_part = folder_name[:-4]
            
            if label and slide_id_part:
                slide_data.append({
                    'case_id': slide_id_part, 
                    'folder_path': folder_path,
                    'label': label
                })
            else:
                logger(f"Info: Skipping folder (name does not end with _HIGH or _LOW, or not a directory): {folder_name}")
    
    if not slide_data:
        logger("METADATA ERROR: No valid slide patch folders found matching _HIGH/_LOW suffix.")
        return pd.DataFrame()

    metadata_df_local = pd.DataFrame(slide_data)
    logger(f"Found {len(metadata_df_local)} potential slide patch folders.")

    problematic_folders_to_exclude = config.get("PROBLEM_SLIDES_EXCLUDE_LIST", [])
    if problematic_folders_to_exclude:
        initial_len = len(metadata_df_local)
        metadata_df_local = metadata_df_local[~metadata_df_local['folder_path'].isin(problematic_folders_to_exclude)].reset_index(drop=True)
        if initial_len - len(metadata_df_local) > 0:
            logger(f"Excluded {initial_len - len(metadata_df_local)} predefined problematic folders.")
            
    if len(metadata_df_local) == 0:
        logger("METADATA ERROR: No slide patch folders remaining after exclusion or initial scan.")
        return pd.DataFrame()
        
    required_cols = ['case_id', 'folder_path', 'label']
    if not all(col in metadata_df_local.columns for col in required_cols):
        missing_cols = [c for c in required_cols if c not in metadata_df_local.columns]
        logger(f"METADATA ERROR: Missing required columns from generated metadata: {missing_cols}")
        return pd.DataFrame()
    
    metadata_df_local.dropna(subset=required_cols, inplace=True)
    metadata_df_local.reset_index(drop=True, inplace=True)
    
    if len(metadata_df_local) < config['NUM_FOLDS'] and len(metadata_df_local) > 0:
         logger(f"METADATA WARNING: Data has {len(metadata_df_local)} samples, which is less than NUM_FOLDS={config['NUM_FOLDS']}. Adjust NUM_FOLDS or add more data. Proceeding if possible...")
    elif len(metadata_df_local) == 0:
        logger(f"METADATA ERROR: No data remaining after processing.")
        return pd.DataFrame()

    logger(f"Prepared metadata for {len(metadata_df_local)} slide patch folders.");
    logger("Head:\n" + metadata_df_local.head().to_string())
    return metadata_df_local

# ==============================================================================
# 5. DATA TRANSFORMS
# ==============================================================================
train_transform = None
val_transform = None
FM_EXPECTED_INPUT_SIZE_SCRIPT = None
FM_NORM_MEAN_SCRIPT = None
FM_NORM_STD_SCRIPT = None

def define_transforms(config):
    global train_transform, val_transform, FM_EXPECTED_INPUT_SIZE_SCRIPT, FM_NORM_MEAN_SCRIPT, FM_NORM_STD_SCRIPT

    HF_MODEL_NAME_FOR_PROCESSOR = config["FOUNDATION_MODEL_NAME"]
    FM_EXPECTED_INPUT_SIZE_SCRIPT = config["FM_EXPECTED_INPUT_SIZE"]
    FM_NORM_MEAN_SCRIPT = [0.485, 0.456, 0.406]; FM_NORM_STD_SCRIPT = [0.229, 0.224, 0.225]

    try:
        image_processor = AutoImageProcessor.from_pretrained(HF_MODEL_NAME_FOR_PROCESSOR, use_fast=False)
        logger(f"Script: Loaded AutoImageProcessor for {HF_MODEL_NAME_FOR_PROCESSOR}")
        if hasattr(image_processor, 'size') and image_processor.size is not None:
            if isinstance(image_processor.size, dict):
                size_val = image_processor.size.get('shortest_edge', image_processor.size.get('height'))
                if size_val is not None: FM_EXPECTED_INPUT_SIZE_SCRIPT = size_val
            elif isinstance(image_processor.size, int): FM_EXPECTED_INPUT_SIZE_SCRIPT = image_processor.size
        elif hasattr(image_processor, 'config') and hasattr(image_processor.config, 'image_size') and image_processor.config.image_size is not None:
             FM_EXPECTED_INPUT_SIZE_SCRIPT = image_processor.config.image_size
        
        if FM_EXPECTED_INPUT_SIZE_SCRIPT != config["FM_EXPECTED_INPUT_SIZE"]:
             logger(f"Script: Updating FM_EXPECTED_INPUT_SIZE from {config['FM_EXPECTED_INPUT_SIZE']} to {FM_EXPECTED_INPUT_SIZE_SCRIPT} based on AutoImageProcessor.")
             config["FM_EXPECTED_INPUT_SIZE"] = FM_EXPECTED_INPUT_SIZE_SCRIPT
        
        FM_NORM_MEAN_SCRIPT = getattr(image_processor, 'image_mean', FM_NORM_MEAN_SCRIPT)
        FM_NORM_STD_SCRIPT = getattr(image_processor, 'image_std', FM_NORM_STD_SCRIPT)
        logger(f"Script: Using params from processor: Size={FM_EXPECTED_INPUT_SIZE_SCRIPT}, Mean={FM_NORM_MEAN_SCRIPT}, Std={FM_NORM_STD_SCRIPT}")
    except Exception as e:
        logger(f"Script: Could not load AutoImageProcessor: {e}. Using defaults from CONFIG. FM_EXPECTED_INPUT_SIZE will be {config['FM_EXPECTED_INPUT_SIZE']}");
        FM_EXPECTED_INPUT_SIZE_SCRIPT = config["FM_EXPECTED_INPUT_SIZE"]

    transform_list_train = []
    if config["PATCH_SIZE"] != FM_EXPECTED_INPUT_SIZE_SCRIPT:
        transform_list_train.append(transforms.Resize((FM_EXPECTED_INPUT_SIZE_SCRIPT, FM_EXPECTED_INPUT_SIZE_SCRIPT)))
    transform_list_train.extend([
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(degrees=(0,360)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
        transforms.ToTensor(), transforms.Normalize(mean=FM_NORM_MEAN_SCRIPT, std=FM_NORM_STD_SCRIPT)])
    train_transform = transforms.Compose(transform_list_train)
    
    transform_list_val = []
    if config["PATCH_SIZE"] != FM_EXPECTED_INPUT_SIZE_SCRIPT:
        transform_list_val.append(transforms.Resize((FM_EXPECTED_INPUT_SIZE_SCRIPT, FM_EXPECTED_INPUT_SIZE_SCRIPT)))
    transform_list_val.extend([transforms.ToTensor(), transforms.Normalize(mean=FM_NORM_MEAN_SCRIPT, std=FM_NORM_STD_SCRIPT)])
    val_transform = transforms.Compose(transform_list_val)
    logger("Script: Data transforms defined.")

# ==============================================================================
# 6. MILWSIDataset CLASS (FOR PRE-EXTRACTED PATCHES)
# ==============================================================================
class MILWSIDataset(Dataset):
    def __init__(self, metadata_df, num_patches, transform=None, 
                 fm_input_size_cfg=224, valid_patch_extensions=None):
        self.metadata = metadata_df.reset_index(drop=True)
        self.num_patches_to_sample = num_patches
        self.transform = transform
        self.fm_input_size = fm_input_size_cfg
        self.valid_patch_extensions = valid_patch_extensions if valid_patch_extensions else ['.png', '.jpg', '.jpeg']

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        try:
            row = self.metadata.iloc[idx]
            folder_path = row['folder_path']
            label_str = row['label']
            label = 1 if label_str.upper() == 'HIGH' else 0

            if not os.path.isdir(folder_path):
                logger(f"WORKER_ERROR (idx {idx}): Patch folder not found: {folder_path}. Returning zero bag.")
                bag_of_patches = torch.zeros(self.num_patches_to_sample, 3, self.fm_input_size, self.fm_input_size)
                return bag_of_patches, torch.tensor(label, dtype=torch.float)

            patch_files = [f for f in os.listdir(folder_path) 
                           if os.path.isfile(os.path.join(folder_path, f)) and 
                              os.path.splitext(f)[1].lower() in self.valid_patch_extensions]

            if not patch_files:
                logger(f"WORKER_WARNING (idx {idx}): No valid patches found in {folder_path} (Exts: {self.valid_patch_extensions}). Returning zero bag.")
                bag_of_patches = torch.zeros(self.num_patches_to_sample, 3, self.fm_input_size, self.fm_input_size)
                return bag_of_patches, torch.tensor(label, dtype=torch.float)

            if len(patch_files) < self.num_patches_to_sample:
                selected_patch_names = random.choices(patch_files, k=self.num_patches_to_sample)
            else:
                selected_patch_names = random.sample(patch_files, self.num_patches_to_sample)
            
            patches_tensor_list = []
            for patch_name in selected_patch_names:
                patch_path = os.path.join(folder_path, patch_name)
                try:
                    patch_img = Image.open(patch_path).convert('RGB')
                    if self.transform:
                        patch_img = self.transform(patch_img)
                    patches_tensor_list.append(patch_img)
                except Exception as e_img:
                    logger(f"WORKER_ERROR (idx {idx}): Failed to load/transform patch {patch_path}: {e_img}. Using zero patch.")
                    zero_patch = torch.zeros(3, self.fm_input_size, self.fm_input_size)
                    patches_tensor_list.append(zero_patch)
            
            while len(patches_tensor_list) < self.num_patches_to_sample:
                 logger(f"WORKER_WARNING (idx {idx}): Padding bag for {folder_path} due to insufficient patches after loading. Expected {self.num_patches_to_sample}, have {len(patches_tensor_list)}.")
                 zero_patch = torch.zeros(3, self.fm_input_size, self.fm_input_size)
                 patches_tensor_list.append(zero_patch)
            
            if len(patches_tensor_list) == self.num_patches_to_sample:
                bag_of_patches = torch.stack(patches_tensor_list)
            else:
                logger(f"WORKER_CRITICAL (idx {idx}): Bag size mismatch for {folder_path}. Expected {self.num_patches_to_sample}, got {len(patches_tensor_list)}. Returning full zero bag.")
                bag_of_patches = torch.zeros(self.num_patches_to_sample, 3, self.fm_input_size, self.fm_input_size)

            return bag_of_patches, torch.tensor(label, dtype=torch.float)

        except Exception as e_worker:
            worker_info = torch.utils.data.get_worker_info()
            worker_id_str = f"WorkerID={worker_info.id}" if worker_info else "MainThread"
            problematic_item_info = "unknown_item_info"
            try:
                if hasattr(self, 'metadata') and idx < len(self.metadata):
                    problematic_item_info = f"folder_path='{self.metadata.iloc[idx]['folder_path']}'"
            except: pass
            
            logger(f"!!!!!! GETITEM_EXCEPTION IN DATALOADER WORKER ({worker_id_str}), for item_idx={idx}, {problematic_item_info} !!!!!!")
            import traceback
            logger("!!!!!! Worker Traceback START !!!!!!"); logger(traceback.format_exc()); logger("!!!!!! Worker Traceback END !!!!!!")
            
            error_dummy_bag = torch.zeros(self.num_patches_to_sample, 3, self.fm_input_size, self.fm_input_size)
            error_dummy_label = torch.tensor(0.0, dtype=torch.float)
            return error_dummy_bag, error_dummy_label

# ==============================================================================
# 7. AttentionMIL MODEL CLASS
# ==============================================================================
AttentionMIL = None 

def define_mil_model(current_config_ref):
    global AttentionMIL

    def get_fm_feat_extractor_internal():
        model_hf_name = current_config_ref["FOUNDATION_MODEL_NAME"]
        logger(f"Attempting to load Hugging Face model: {model_hf_name} as feature extractor...")
        try:
            hf_model = AutoModel.from_pretrained(model_hf_name)
            logger(f"Successfully loaded Hugging Face model: {model_hf_name}")
            if hasattr(hf_model.config, 'hidden_size'):
                actual_feature_dim = hf_model.config.hidden_size
                if actual_feature_dim != current_config_ref["FEATURE_DIM"]:
                    logger(f"Updating current_config_ref['FEATURE_DIM'] from {current_config_ref['FEATURE_DIM']} to {actual_feature_dim} based on {model_hf_name}.")
                    current_config_ref["FEATURE_DIM"] = actual_feature_dim
                else:
                    logger(f"Confirmed FEATURE_DIM ({actual_feature_dim}) from {model_hf_name}.config matches current_config_ref.")
            else:
                logger(f"Warning: Could not infer hidden_size from {model_hf_name}.config. Using current_config_ref['FEATURE_DIM']={current_config_ref['FEATURE_DIM']}.")
            return hf_model
        except Exception as e:
            logger(f"!!!!!! FAILED to load HF model {model_hf_name}: {e} !!!!!!");
            import traceback; logger(traceback.format_exc()); raise

    class MILModel(nn.Module):
        def __init__(self, feature_dim_from_config=current_config_ref['FEATURE_DIM'], 
                     hidden_dim_attention_from_config=current_config_ref['HIDDEN_DIM_ATTENTION'],
                     dropout_classifier_from_config=current_config_ref["DROPOUT_CLASSIFIER"]):
            super().__init__()
            logger(f"Initializing MILModel with {current_config_ref['FOUNDATION_MODEL_NAME']}.")
            self.feature_extractor = get_fm_feat_extractor_internal()
            
            final_feature_dim = current_config_ref['FEATURE_DIM']
            logger(f"  Defining Attention/Classifier layers with Feature_dim = {final_feature_dim}")

            self.attention_V = nn.Sequential(nn.Linear(final_feature_dim, hidden_dim_attention_from_config), nn.Tanh())
            self.attention_U = nn.Sequential(nn.Linear(final_feature_dim, hidden_dim_attention_from_config), nn.Sigmoid())
            self.attention_weights_layer = nn.Linear(hidden_dim_attention_from_config, 1)
            self.classifier = nn.Sequential(
                nn.Dropout(dropout_classifier_from_config),
                nn.Linear(final_feature_dim, 1),
                nn.Sigmoid()
            )
            logger(f"MILModel with {current_config_ref['FOUNDATION_MODEL_NAME']} (Dropout: {dropout_classifier_from_config}) initialized.")

        def forward(self, x):
            B, N, C, H_fm, W_fm = x.shape
            x_flat = x.view(B * N, C, H_fm, W_fm)
            transformer_outputs = self.feature_extractor(pixel_values=x_flat)
            H_features_flat = transformer_outputs.last_hidden_state[:, 0, :]
            
            expected_dim_by_layer = self.attention_V[0].in_features
            if H_features_flat.shape[1] != expected_dim_by_layer:
                logger(f"!!!!!! MISMATCH in forward: H_features_flat dim {H_features_flat.shape[1]} vs Layer Expected {expected_dim_by_layer} !!!!!!")
                raise ValueError(f"Feature dimension mismatch in forward. Model out: {H_features_flat.shape[1]}, Expected by layers: {expected_dim_by_layer}")

            H_features = H_features_flat.view(B, N, -1)
            A_V = self.attention_V(H_features)
            A_U = self.attention_U(H_features)
            A_scores = self.attention_weights_layer(A_V * A_U)
            A_weights_softmax = torch.softmax(A_scores, dim=1)
            M_bag_representation = torch.sum(A_weights_softmax * H_features, dim=1)
            Y_prob = self.classifier(M_bag_representation)
            return Y_prob.squeeze(1)
    
    AttentionMIL = MILModel
    logger("AttentionMIL (as MILModel class for pre-patched data) definition completed.")

# ==============================================================================
# 8. EarlyStopping CLASS
# ==============================================================================
class EarlyStopping:
    def __init__(self, patience, min_delta, mode='max', verbose=True):
        self.patience=patience; self.min_delta=min_delta; self.mode=mode; self.verbose=verbose
        self.counter=0; self.best_score=None; self.early_stop_triggered=False
        if mode not in ['min','max']: raise ValueError("Mode must be 'min' or 'max'.")
        self.delta_sign = 1 if mode == 'max' else -1
    def __call__(self, current_score):
        log_msg_prefix="EarlyStopping: "; log_msg_console=None
        if self.best_score is None: self.best_score=current_score; log_msg_console=f"Initial best: {self.best_score:.4f}."
        elif np.isnan(current_score): log_msg_console="Score NaN, no improvement."; self.counter+=1
        elif (current_score*self.delta_sign) > (self.best_score*self.delta_sign + abs(self.min_delta*self.delta_sign)):
            log_msg_console=f"Improved {self.best_score:.4f} -> {current_score:.4f}."
            self.best_score=current_score; self.counter=0
        else: self.counter+=1;log_msg_console=f"No improvement for {self.counter} epochs. Best:{self.best_score:.4f}, Current:{current_score:.4f}"
        if self.verbose and log_msg_console: print(log_msg_prefix + log_msg_console)
        if self.counter>=self.patience:
            final_log_msg=f"TRIGGERED after {self.patience} epochs. Best score: {self.best_score:.4f}."
            print(log_msg_prefix+final_log_msg); logger(log_msg_prefix+final_log_msg)
            self.early_stop_triggered=True
        return self.early_stop_triggered

# ==============================================================================
# 9. train_one_epoch and evaluate FUNCTIONS
# ==============================================================================
def train_one_epoch(model, loader, optimizer, criterion, device, config_ref):
    model.train(); running_loss = 0.0; all_preds_prob, all_labels_true = [], []
    progress_bar = tqdm(loader, desc="Train Epoch", leave=False, dynamic_ncols=True)
    for bags, labels in progress_bar:
        bags, labels = bags.to(device), labels.to(device).float(); optimizer.zero_grad()
        preds_prob = model(bags); loss = criterion(preds_prob, labels); loss.backward(); optimizer.step()
        running_loss += loss.item() * bags.size(0)
        all_preds_prob.extend(preds_prob.detach().cpu().numpy()); all_labels_true.extend(labels.cpu().numpy())
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")
    epoch_loss = running_loss / len(loader.dataset) if len(loader.dataset) > 0 else 0.0
    all_preds_prob,all_labels_true = np.array(all_preds_prob), np.array(all_labels_true)
    try:
        epoch_auc = roc_auc_score(all_labels_true, all_preds_prob) if len(np.unique(all_labels_true)) > 1 else 0.5
        epoch_acc = accuracy_score(all_labels_true, all_preds_prob >= config_ref['PREDICTION_THRESHOLD'])
    except ValueError:
        epoch_auc = 0.5 
        epoch_acc = np.mean((all_preds_prob >= config_ref['PREDICTION_THRESHOLD']) == all_labels_true) if len(all_labels_true) > 0 else 0.0
    return epoch_loss, epoch_acc, epoch_auc

def evaluate(model, loader, criterion, device, config_ref):
    model.eval(); total_loss = 0.0; all_preds_prob, all_labels_true = [], []
    progress_bar = tqdm(loader, desc="Validate ", leave=False, dynamic_ncols=True)
    with torch.no_grad():
        for i, (bags, labels) in enumerate(progress_bar):
            bags, labels = bags.to(device), labels.to(device).float(); preds_prob = model(bags)
            loss = criterion(preds_prob, labels); total_loss += loss.item() * bags.size(0)
            all_preds_prob.extend(preds_prob.cpu().numpy()); all_labels_true.extend(labels.cpu().numpy())
            avg_batch_loss = total_loss / ((i + 1) * bags.size(0)) if (i + 1) * bags.size(0) > 0 else float('nan')
            progress_bar.set_postfix(loss=f"{avg_batch_loss:.4f}")
    epoch_loss = total_loss / len(loader.dataset) if len(loader.dataset) > 0 else 0.0
    all_preds_prob,all_labels_true = np.array(all_preds_prob), np.array(all_labels_true)
    try:
        epoch_auc = roc_auc_score(all_labels_true, all_preds_prob) if len(np.unique(all_labels_true)) > 1 else 0.5
        epoch_acc = accuracy_score(all_labels_true, all_preds_prob >= config_ref['PREDICTION_THRESHOLD'])
    except ValueError:
        epoch_auc = 0.5
        epoch_acc = np.mean((all_preds_prob >= config_ref['PREDICTION_THRESHOLD']) == all_labels_true) if len(all_labels_true) > 0 else 0.0
    return epoch_loss, epoch_acc, epoch_auc

# ==============================================================================
# 10. train_kfold_system FUNCTION
# ==============================================================================
def train_kfold_system(model_class_arg, data_df_arg, config_arg, device_arg, current_train_transform, current_val_transform):
    logger(f"\nStarting {config_arg['NUM_FOLDS']}-Fold CV on {device_arg} with {config_arg.get('FOUNDATION_MODEL_NAME', 'default')} backbone (Pre-Patched Data)...")
    y_encoded = data_df_arg['label'].map({'LOW': 0, 'HIGH': 1}).values
    
    if pd.isna(y_encoded).any():
        logger("ERROR: Found NaN in y_encoded labels after mapping. Check 'label' column in metadata.")
        logger(f"Unique labels before mapping: {data_df_arg['label'].unique()}")
        return pd.DataFrame()

    skf = StratifiedKFold(n_splits=config_arg['NUM_FOLDS'], shuffle=True, random_state=config_arg['SEED'])
    fold_metrics_summary = []
    yag_client = None
    if config_arg.get("ENABLE_EMAIL_NOTIFICATIONS", False) and all(config_arg.get(k) for k in ["SENDER_EMAIL", "SENDER_EMAIL_PASSWORD", "RECEIVER_EMAIL"]):
        try: logger("Initializing yagmail client..."); yag_client = yagmail.SMTP(config_arg["SENDER_EMAIL"], config_arg["SENDER_EMAIL_PASSWORD"]); logger("Yagmail client OK.")
        except Exception as e_yag: logger(f"!! Yagmail client INIT FAILED: {e_yag}. Notifications disabled. !!"); yag_client = None
    elif config_arg.get("ENABLE_EMAIL_NOTIFICATIONS", False): logger("Email notifications enabled but not all sender/receiver/password details configured. Disabled.")

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(data_df_arg)), y_encoded)):
        logger(f"\n{'='*25} Fold {fold+1}/{config_arg['NUM_FOLDS']} {'='*25}")
        train_df = data_df_arg.iloc[train_idx].reset_index(drop=True)
        val_df = data_df_arg.iloc[val_idx].reset_index(drop=True)
        
        if len(train_df) == 0 or len(val_df) == 0:
            logger(f"!! F{fold+1} ERR: train_df ({len(train_df)}) or val_df ({len(val_df)}) is empty. Skipping fold. !!");
            fold_metrics_summary.append({'fold':fold+1, 'best_val_auc':np.nan, 'best_epoch_model_saved':-1, 'val_auc_at_model_save': np.nan, 'epochs_run':0})
            continue
        logger(f"Training: {len(train_df)} slide folders, Validation: {len(val_df)} slide folders.")

        train_dset = MILWSIDataset(train_df, 
                                   num_patches=config_arg['NUM_PATCHES'], 
                                   transform=current_train_transform, 
                                   fm_input_size_cfg=config_arg["FM_EXPECTED_INPUT_SIZE"],
                                   valid_patch_extensions=config_arg["VALID_PATCH_EXTENSIONS"])
        val_dset = MILWSIDataset(val_df, 
                                 num_patches=config_arg['NUM_PATCHES'], 
                                 transform=current_val_transform, 
                                 fm_input_size_cfg=config_arg["FM_EXPECTED_INPUT_SIZE"],
                                 valid_patch_extensions=config_arg["VALID_PATCH_EXTENSIONS"])
        
        train_loader = DataLoader(train_dset, batch_size=config_arg['BATCH_SIZE'], shuffle=True, num_workers=config_arg['NUM_WORKERS_TRAIN'], pin_memory=device_arg.type == 'cuda', drop_last= (len(train_dset) % config_arg['BATCH_SIZE'] == 1) )
        val_loader = DataLoader(val_dset, batch_size=config_arg['BATCH_SIZE'], shuffle=False, num_workers=config_arg['NUM_WORKERS_VAL'], pin_memory=device_arg.type == 'cuda')
        
        model = model_class_arg().to(device_arg)
        for param in model.feature_extractor.parameters(): param.requires_grad = False
        logger("Initial backbone frozen."); 
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=config_arg['LEARNING_RATE'], weight_decay=config_arg['WEIGHT_DECAY'])
        logger(f"Initial optimizer for head. LR: {config_arg['LEARNING_RATE']:.1e}, WD: {config_arg['WEIGHT_DECAY']:.1e}"); 
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=max(1, config_arg['PATIENCE']//3 -1), verbose=False)
        criterion = nn.BCELoss(); 
        early_stopper = EarlyStopping(patience=config_arg['PATIENCE'], min_delta=config_arg['MIN_DELTA_EARLY_STOP'], verbose=True)
        best_val_auc_for_saving_model = 0.0; best_epoch_model_saved_at = -1

        for epoch in range(config_arg['EPOCHS']):
            print(f"\n--- Epoch {epoch+1}/{config_arg['EPOCHS']} (Fold {fold+1}) ---")
            epoch_start_time = time.time()
            if epoch == config_arg.get("FREEZE_BACKBONE_EPOCHS", 0) and config_arg.get("FREEZE_BACKBONE_EPOCHS", 0) > 0 :
                logger(f"Epoch {epoch+1}: Unfreezing backbone & re-init optimizer."); 
                for p in model.feature_extractor.parameters(): p.requires_grad_(True)
                head_params = list(model.attention_V.parameters()) + list(model.attention_U.parameters()) + list(model.attention_weights_layer.parameters()) + list(model.classifier.parameters())
                backbone_lr = config_arg['LEARNING_RATE'] * config_arg.get('BACKBONE_LR_FACTOR', 0.1)
                optimizer_params = [{'params': model.feature_extractor.parameters(), 'lr': backbone_lr}, {'params': head_params, 'lr': config_arg['LEARNING_RATE']}]
                optimizer = optim.AdamW(optimizer_params, weight_decay=config_arg['WEIGHT_DECAY']); 
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=max(1, config_arg['PATIENCE']//3-1), verbose=False)
                logger(f"Optimizer re-init. Head LR: {config_arg['LEARNING_RATE']:.1e}, Backbone LR: {backbone_lr:.1e}")
            elif epoch == 0 and config_arg.get("FREEZE_BACKBONE_EPOCHS", 0) == 0:
                 logger(f"Epoch {epoch+1}: Backbone starts unfrozen. Setting up full model optimizer."); 
                 for p in model.feature_extractor.parameters(): p.requires_grad_(True)
                 head_params = list(model.attention_V.parameters()) + list(model.attention_U.parameters()) + list(model.attention_weights_layer.parameters()) + list(model.classifier.parameters())
                 backbone_lr = config_arg['LEARNING_RATE'] * config_arg.get('BACKBONE_LR_FACTOR', 1.0)
                 optimizer_params = [{'params': model.feature_extractor.parameters(), 'lr': backbone_lr}, {'params': head_params, 'lr': config_arg['LEARNING_RATE']}]
                 optimizer = optim.AdamW(optimizer_params, weight_decay=config_arg['WEIGHT_DECAY']); 
                 scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=max(1, config_arg['PATIENCE']//3-1), verbose=False)
                 logger(f"Optimizer for full model. Head LR: {config_arg['LEARNING_RATE']:.1e}, Backbone LR: {backbone_lr:.1e}")

            train_loss, train_acc, train_auc = train_one_epoch(model, train_loader, optimizer, criterion, device_arg, config_arg)
            val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion, device_arg, config_arg)
            epoch_duration = time.time() - epoch_start_time
            logger(f"  E{epoch+1} F{fold+1}: TrL:{train_loss:.3f} TrAcc:{train_acc:.3f} TrAUC:{train_auc:.3f} | VL:{val_loss:.3f} VAcc:{val_acc:.3f} VAUC:{val_auc:.3f} (T:{epoch_duration:.0f}s)")
            for i_p, pg in enumerate(optimizer.param_groups): logger(f"    LR Grp {i_p}: {pg['lr']:.1e}")
            
            if not np.isnan(val_auc):
                scheduler.step(val_auc)
                if val_auc > best_val_auc_for_saving_model:
                    best_val_auc_for_saving_model = val_auc; best_epoch_model_saved_at = epoch + 1
                    save_path = os.path.join(config_arg['RESULTS_DIR'], f"best_model_fold{fold+1}.pth"); torch.save(model.state_dict(), save_path)
                    logger(f"    --> Best model saved: {os.path.basename(save_path)} (VAUC: {best_val_auc_for_saving_model:.4f})")
                if early_stopper(val_auc):
                    if yag_client:
                        try: subject=f"[MIL PrePatched] EarlyStop F{fold+1} E{epoch+1}"; body=f"EarlyStop F{fold+1} @ E{epoch+1} ({config_arg['FOUNDATION_MODEL_NAME']}).\nBestVAUC(stopper): {early_stopper.best_score:.4f} (model saved @ E{best_epoch_model_saved_at} w/ AUC {best_val_auc_for_saving_model:.4f}).\nLast: TrAUC {train_auc:.4f}, ValAUC {val_auc:.4f}"; yag_client.send(to=config_arg["RECEIVER_EMAIL"],subject=subject,contents=body); logger(f"Sent EarlyStop email.")
                        except Exception as e_ml: logger(f"!! EmailFAIL EarlyStop: {e_ml} !!")
                    break
            else: logger(f"    WARN: Val AUC is NaN - E{epoch+1}, F{fold+1}. Skipping scheduler step and early stopping check for this epoch.")
        
        final_best_auc_fold = early_stopper.best_score if early_stopper.best_score is not None and not np.isnan(early_stopper.best_score) else 0.0
        fold_metrics_summary.append({'fold':fold+1, 'best_val_auc':final_best_auc_fold, 'best_epoch_model_saved':best_epoch_model_saved_at, 'val_auc_at_model_save': best_val_auc_for_saving_model, 'epochs_run':epoch+1})
        logger(f"F{fold+1} done. Reported Best Val AUC (from early stopper): {final_best_auc_fold:.4f} (Model actually saved at ep{best_epoch_model_saved_at} had VAUC:{best_val_auc_for_saving_model:.4f}).")
        if device_arg.type == 'cuda': torch.cuda.empty_cache(); gc.collect()
    
    if yag_client:
        try: subject=f"[MIL PrePatched] K-Fold DONE"; body=f"K-Fold ({config_arg['FOUNDATION_MODEL_NAME']}) Done.\nSummary:\n{pd.DataFrame(fold_metrics_summary).to_string()}\nLogs: {os.path.abspath(config_arg['RESULTS_DIR'])}"; yag_client.send(to=config_arg["RECEIVER_EMAIL"],subject=subject,contents=body); logger(f"Sent K-Fold DONE email.")
        except Exception as e_ml_fin: logger(f"!! EmailFAIL KFoldDone: {e_ml_fin} !!")
    
    summary_df = pd.DataFrame(fold_metrics_summary)
    logger("\n" + "="*25 + f" K-Fold CV Summary ({config_arg['FOUNDATION_MODEL_NAME']} - PrePatched) " + "="*25); logger(summary_df.to_string())
    avg_auc = summary_df['best_val_auc'].mean() if not summary_df['best_val_auc'].empty and summary_df['best_val_auc'].notna().any() else float('nan')
    std_auc = summary_df['best_val_auc'].std() if not summary_df['best_val_auc'].empty and summary_df['best_val_auc'].notna().any() else float('nan')
    logger(f"Avg Best Val AUC: {avg_auc:.4f} +/- {std_auc:.4f}")
    sanitized_model_name = config_arg['FOUNDATION_MODEL_NAME'].replace('/', '_').replace('\\', '_').replace(':', '_')
    summary_file_name = f"kfold_summary_{sanitized_model_name}_prepatched_hptuned.csv" # Updated name
    summary_save_path = os.path.join(config_arg['RESULTS_DIR'], summary_file_name)
    try: summary_df.to_csv(summary_save_path, index=False); logger(f"K-Fold summary saved to {summary_save_path}")
    except Exception as e_csv: logger(f"!!!!!! FAILED to save K-Fold summary CSV: {e_csv} !!!!!!")
    
    # <--- MODIFICATION: Add plots --->
    try:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        summary_df.plot(kind='bar', x='fold', y='best_val_auc', ax=plt.gca(), legend=None)
        plt.title('Best Validation AUC per Fold')
        plt.ylabel('AUC')
        plt.xlabel('Fold')
        plt.xticks(rotation=0)
        plt.grid(axis='y', linestyle='--')

        plt.subplot(1, 2, 2)
        summary_df.plot(kind='bar', x='fold', y='epochs_run', ax=plt.gca(), color='skyblue', legend=None)
        plt.title('Epochs Run per Fold')
        plt.ylabel('Number of Epochs')
        plt.xlabel('Fold')
        plt.xticks(rotation=0)
        plt.grid(axis='y', linestyle='--')
        
        plt.tight_layout()
        plot_save_path = os.path.join(config_arg['RESULTS_DIR'], f"kfold_summary_plots_{sanitized_model_name}_prepatched_hptuned.png")
        plt.savefig(plot_save_path)
        logger(f"K-Fold summary plots saved to {plot_save_path}")
        plt.close() # Close the plot to free memory
    except Exception as e_plot:
        logger(f"!!!!!! FAILED to generate or save K-Fold summary plots: {e_plot} !!!!!!")
        import traceback
        logger(traceback.format_exc())


    return summary_df

# ==============================================================================
# 11. main_training_process FUNCTION
# ==============================================================================
def main_training_process(current_metadata_df, current_config, current_device, current_train_transform, current_val_transform):
    if not isinstance(current_metadata_df, pd.DataFrame) or current_metadata_df.empty:
        logger("!! main: Received empty/invalid metadata_df. Halting training. !!"); return pd.DataFrame()
    if len(current_metadata_df) < current_config['NUM_FOLDS']:
        logger(f"!! main: Metadata has {len(current_metadata_df)} rows, which is less than NUM_FOLDS={current_config['NUM_FOLDS']}. Consider reducing NUM_FOLDS or ensure enough data. Halting training. !!")
        return pd.DataFrame()
        
    logger(f"\nStarting main K-Fold training block with {current_config['FOUNDATION_MODEL_NAME']} (Pre-Patched Data)...")
    start_overall_training_time = time.time()
    
    results_df = train_kfold_system(AttentionMIL, current_metadata_df, current_config, current_device, current_train_transform, current_val_transform)
    
    total_training_duration = time.time() - start_overall_training_time
    logger(f"Total K-Fold Training Duration: {total_training_duration/3600:.2f} hours ({total_training_duration:.0f} seconds)")
    return results_df

# ==============================================================================
# 12. MAIN EXECUTION BLOCK
# ==============================================================================
if __name__ == '__main__':
    if sys.platform == "win32":
        current_start_method = mp.get_start_method(allow_none=True)
        if current_start_method != 'spawn':
            try:
                mp.set_start_method('spawn', force=True)
                logger("Script: Set mp start method to 'spawn'.")
            except RuntimeError as e:
                logger(f"Script: mp start method already set ({current_start_method}) or 'spawn' not forced. Error: {e}")
        else:
            logger(f"Script: mp start method is already 'spawn'.")

    os.makedirs(CONFIG['RESULTS_DIR'], exist_ok=True)
    
    logger(f"Script execution started in __main__ block (Log: {log_path}).")
    logger(f"CONFIG Used: {CONFIG}")

    DEVICE_main = setup_device()
    set_seed(CONFIG['SEED'])

    define_mil_model(CONFIG)
    logger(f"After define_mil_model, CONFIG['FEATURE_DIM'] is now: {CONFIG['FEATURE_DIM']}")

    define_transforms(CONFIG)
    logger("Script: Data transforms defined using potentially updated CONFIG.")

    metadata_df_main = load_and_prepare_metadata(CONFIG)

    if metadata_df_main is not None and not metadata_df_main.empty:
        kfold_results_df_output = main_training_process(metadata_df_main, CONFIG, DEVICE_main, train_transform, val_transform)
        logger("Script main_training_process finished.")
    else:
        logger("Script: metadata_df is empty or None after loading. Halting before training.")
    
    logger("--- Script Finished ---")