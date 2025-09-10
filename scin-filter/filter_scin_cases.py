import pandas as pd
import os
import ast
from tqdm import tqdm
from google.cloud import storage

# ---------- Step 0: Setup ----------
# Ensure you installed:
# pip install pandas tqdm google-cloud-storage

# Paths to your CSVs
cases_csv = "scin_cases.csv"
labels_csv = "scin_labels.csv"

# Where to save images
save_dir = "cosmetic_dataset"
os.makedirs(save_dir, exist_ok=True)

# Cosmetic conditions of interest (lowercase for matching)
cosmetic_conditions = [
    "acne",
    "post-inflammatory hyperpigmentation",
]

# ---------- Step 1: Load CSVs ----------
cases = pd.read_csv(cases_csv)
labels = pd.read_csv(labels_csv)

# Merge on case_id
df = pd.merge(cases, labels, on="case_id")
print("Total merged rows:", len(df))

# ---------- Step 2: Filter for cosmetic conditions ----------
def has_cosmetic_label(label_str):
    try:
        label_dict = ast.literal_eval(label_str)  # convert string to dict
        for key in label_dict.keys():
            if key.lower() in cosmetic_conditions:
                return True
        return False
    except:
        return False

filtered_df = df[df["weighted_skin_condition_label"].apply(has_cosmetic_label)]
print("Filtered dataset (cosmetic only):", len(filtered_df))

# Save filtered CSV for reference
filtered_df.to_csv("cosmetic_cases.csv", index=False)

# ---------- Step 3: Download images ----------
client = storage.Client.create_anonymous_client()
bucket = client.bucket("dx-scin-public-data")

for _, row in tqdm(filtered_df.iterrows(), total=len(filtered_df)):
    image_path = row["image_1_path"]  # path inside GCS bucket
    # Extract the first cosmetic label for folder name
    label_dict = ast.literal_eval(row["weighted_skin_condition_label"])
    # pick first matching cosmetic label
    condition = next((k for k in label_dict.keys() if k.lower() in cosmetic_conditions), None)
    if condition is None:
        continue

    # Create folder for the condition
    condition_folder = os.path.join(save_dir, condition.replace(" ", "_"))
    os.makedirs(condition_folder, exist_ok=True)

    # Local filename
    filename = os.path.basename(image_path)
    save_path = os.path.join(condition_folder, filename)

    if not os.path.exists(save_path):
        try:
            blob = bucket.blob(image_path)
            blob.download_to_filename(save_path)
        except Exception as e:
            print("Error downloading", image_path, e)

print("Download complete! Images saved in:", save_dir)
