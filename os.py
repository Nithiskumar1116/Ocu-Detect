import os
from PIL import Image

dataset_dir = r"C:\Users\nithi\OneDrive\Desktop\Eye_Disease\dataset"

bad_files = []

for root, dirs, files in os.walk(dataset_dir):
    for f in files:
        path = os.path.join(root, f)
        try:
            with Image.open(path) as img:
                img.verify()  # check for corruption
        except Exception as e:
            bad_files.append(path)

if bad_files:
    print("\n⚠️ Bad or invalid image files found:")
    for b in bad_files:
        print(b)
else:
    print("✅ All images are valid!")
