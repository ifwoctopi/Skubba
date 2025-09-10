import os
import shutil
from sklearn.model_selection import train_test_split

# Path to the downloaded dataset
dataset_dir = "cosmetic_dataset"

# Where to save train/val folders
output_dir = "cosmetic_dataset_split"
train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "val")
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# Split ratio
val_ratio = 0.2  # 20% validation

# Iterate over each condition folder
for condition in os.listdir(dataset_dir):
    condition_folder = os.path.join(dataset_dir, condition)
    if not os.path.isdir(condition_folder):
        continue

    images = [f for f in os.listdir(condition_folder) if f.endswith((".jpg", ".png"))]

    # Stratified split
    train_imgs, val_imgs = train_test_split(images, test_size=val_ratio, random_state=42)

    # Copy train images
    train_condition_folder = os.path.join(train_dir, condition)
    os.makedirs(train_condition_folder, exist_ok=True)
    for img in train_imgs:
        shutil.copy(os.path.join(condition_folder, img), os.path.join(train_condition_folder, img))

    # Copy val images
    val_condition_folder = os.path.join(val_dir, condition)
    os.makedirs(val_condition_folder, exist_ok=True)
    for img in val_imgs:
        shutil.copy(os.path.join(condition_folder, img), os.path.join(val_condition_folder, img))

print("Train/validation split complete!")
print("Train folder:", train_dir)
print("Validation folder:", val_dir)
