import os
import cv2
import matplotlib.pyplot as plt

# ✅ Correct dataset path
dataset_path = r"C:\Users\My Hp\Downloads\archive (6)\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\kidneyk"

categories = ['Normal', 'Cyst', 'Stone', 'Tumor']

print("📂 Dataset path:", dataset_path)

# ✅ Check folders
for category in categories:
    path = os.path.join(dataset_path, category)
    print("Checking:", path, "→", os.path.exists(path))

print("\n--- Showing 25 Images from Stone ---\n")

# ✅ Show 25 images from 
Cyst_path = os.path.join(dataset_path, "Cyst")

images = os.listdir(Cyst_path)[:25]

for img_name in images:
    img_path = os.path.join(Cyst_path, img_name)

    img = cv2.imread(img_path)

    if img is None:
        print("❌ Skipping:", img_name)
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img_rgb)
    plt.title("Cyst in kidney image")
    plt.axis('off')
    plt.show()

    print("✅ Displayed:", img_name)