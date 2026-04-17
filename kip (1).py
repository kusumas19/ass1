import os
import cv2
import matplotlib.pyplot as plt

dataset_path = r"C:\Users\My Hp\Downloads\archive (6)\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\kidneyk"

image_paths = []

# Walk through all folders
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith((".jpg", ".png", ".jpeg")):
            image_paths.append(os.path.join(root, file))

print("Total images found:", len(image_paths))

# Show first 4 images
for i, img_path in enumerate(image_paths[:4]):
    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.subplot(1, 5, i+1)
    plt.imshow(img)
    plt.axis("off")

plt.show()