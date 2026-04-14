import os
import shutil

# Source and destination directories
DATA_DIR = r'C:\Users\chint\Music\hakathon\final_iq_pp_aug\data'
TRAIN_DIR = r'C:\Users\chint\Music\hakathon\final_iq_pp_aug\train'

# Classes (assuming folders named 0, 1, 2, 3, 4)
classes = ['0', '1', '2', '3', '4']

for cls in classes:
    src_folder = os.path.join(DATA_DIR, cls)
    dst_folder = os.path.join(TRAIN_DIR, cls)
    if not os.path.exists(src_folder):
        print(f"Source folder does not exist: {src_folder}")
        continue
    if not os.path.exists(dst_folder):
        os.makedirs(dst_folder)
    for fname in os.listdir(src_folder):
        src_path = os.path.join(src_folder, fname)
        dst_path = os.path.join(dst_folder, fname)
        # Avoid overwriting files with the same name
        if os.path.exists(dst_path):
            base, ext = os.path.splitext(fname)
            i = 1
            while os.path.exists(os.path.join(dst_folder, f"{base}_{i}{ext}")):
                i += 1
            dst_path = os.path.join(dst_folder, f"{base}_{i}{ext}")
        shutil.copy2(src_path, dst_path)
        print(f"Copied {src_path} -> {dst_path}")

print("Merging complete.")
