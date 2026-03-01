import os
import shutil
import random
from PIL import Image
import yaml
from pathlib import Path

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def is_corrupt(file_path):
    try:
        with Image.open(file_path) as img:
            img.verify()
        return False
    except Exception:
        return True

def clean_and_split_data():
    """
    Cleans raw data by removing broken files, then splits it into
    train, val, and test directories based on the config splits.
    """
    config = load_config()
    raw_dir = Path(config['data']['raw_dir'])
    train_dir = Path(config['data']['train_dir'])
    val_dir = Path(config['data']['val_dir'])
    test_dir = Path(config['data']['test_dir'])
    classes = config['data']['classes']
    split_ratio = config['data']['split_ratio']

    # Ensure directories exist
    for d in [train_dir, val_dir, test_dir]:
        for cls in classes:
            (d / cls).mkdir(parents=True, exist_ok=True)

    print("--- Starting Data Cleaning and Splitting ---")
    for cls in classes:
        cls_path = raw_dir / cls
        if not cls_path.exists():
            print(f"Directory {cls_path} not found. Skipping...")
            continue
            
        files = list(cls_path.glob("*.*"))
        valid_files = []
        corrupt_count = 0
        
        # 1. Clean data (Phase 1.2)
        for f in files:
            if is_corrupt(f):
                corrupt_count += 1
                print(f"Removed corrupt/broken image: {f}")
                # Optional: os.remove(f) if you want to permanently delete
            else:
                valid_files.append(f)
                
        print(f"Class '{cls}' - Total: {len(files)}, Valid: {len(valid_files)}, Corrupt/Removed: {corrupt_count}")
        
        # 2. Split data (Phase 2.1)
        # Shuffle deterministically if utils.set_seed was used or just random logic
        random.shuffle(valid_files)
        
        n_total = len(valid_files)
        n_train = int(n_total * split_ratio[0])
        n_val = int(n_total * split_ratio[1])
        
        train_files = valid_files[:n_train]
        val_files = valid_files[n_train:n_train+n_val]
        test_files = valid_files[n_train+n_val:]
        
        def copy_files(file_list, target_root):
            for f in file_list:
                shutil.copy2(f, target_root / cls / f.name)
                
        copy_files(train_files, train_dir)
        copy_files(val_files, val_dir)
        copy_files(test_files, test_dir)
        
        print(f"  -> Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

if __name__ == "__main__":
    from utils import set_seed
    set_seed(42)  # For reproducibility during splits
    clean_and_split_data()
    print("--- Pipeline Preprocessing Complete ---")
