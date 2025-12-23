import os

dataset_path = "dataset"
allowed_extensions = [".jpg", ".jpeg", ".png"]

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        num_files = len([f for f in os.listdir(folder_path) if f.lower().endswith(tuple(allowed_extensions))])
        print(f"{folder}: {num_files} images")