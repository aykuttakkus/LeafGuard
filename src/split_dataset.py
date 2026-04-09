from pathlib import Path
import shutil
import random

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, SEED, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT

random.seed(SEED)

CLASS_NAMES = [
    "Tomato_healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
]

def ensure_dirs():
    for split in ["train", "val", "test"]:
        for class_name in CLASS_NAMES:
            (PROCESSED_DATA_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

def clear_processed():
    if PROCESSED_DATA_DIR.exists():
        shutil.rmtree(PROCESSED_DATA_DIR)
    ensure_dirs()

def split_files():
    for class_name in CLASS_NAMES:
        src_dir = RAW_DATA_DIR / class_name
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {src_dir}")

        files = [p for p in src_dir.iterdir() if p.is_file()]
        random.shuffle(files)

        n = len(files)
        train_end = int(n * TRAIN_SPLIT)
        val_end = train_end + int(n * VAL_SPLIT)

        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]

        for split_name, split_files_list in [
            ("train", train_files),
            ("val", val_files),
            ("test", test_files),
        ]:
            for file_path in split_files_list:
                dst = PROCESSED_DATA_DIR / split_name / class_name / file_path.name
                shutil.copy2(file_path, dst)

        print(f"{class_name}: total={n}, train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

if __name__ == "__main__":
    clear_processed()
    split_files()
    print("Dataset split completed.")
