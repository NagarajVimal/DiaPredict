from PIL import Image
import os

folder = "dataset/train"
for root, dirs, files in os.walk(folder):
    for file in files:
        if file.lower().endswith(".png"):
            path = os.path.join(root, file)
            try:
                img = Image.open(path)
                img.save(path, icc_profile=None)
            except Exception as e:
                print(f"Skipping {file}: {e}")
