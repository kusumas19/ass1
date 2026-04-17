import cv2
import os

folder =  r"C:\Users\My Hp\Downloads\archive (6)\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\kidneyk"

files = os.listdir(folder)

for i in range(len(files)):
    img_path = os.path.join(folder, files[i])

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (400, 400))

    cv2.imshow(f"Image {i+1}", img)

    print("Showing:", files[i])

    cv2.waitKey(25)  # 1 second per image

cv2.destroyAllWindows()