import cv2
import numpy as np
import os
import matplotlib.pyplot as plt



pathImagesSource = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\deepSegmntation\\navSeg\\cyberbee\\trySeg\\'
fileList = [file for file in os.listdir(pathImagesSource) if 'Mask' not in file]
source_image_path = os.path.join(pathImagesSource, 'checkBoard.png')  # Use the first image in the list
source_image_path = os.path.join(pathImagesSource, fileList[4])  # Use the first image in the list

img = cv2.imread(source_image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.title('Source Image')
plt.axis('off')
plt.show()

output_folder = os.path.join(pathImagesSource, 'sendToDay')
os.makedirs(output_folder, exist_ok=True)

h, w = img.shape[:2]

for i in range(100):
    # Random rotation between 5 and 7 degrees (randomly positive or negative)
    angle = np.random.uniform(5, 7) * np.random.choice([-1, 1])
    theta = np.deg2rad(angle)
    cos_a, sin_a = np.cos(theta), np.sin(theta)

    # Small random shearing/skewing
    shear_x = np.random.uniform(-0.15, 0.25)
    shear_y = np.random.uniform(-0.15, 0.25)

    # Homography matrix
    H = np.array([
        [cos_a + shear_x, -sin_a + shear_y, np.random.uniform(-10, 10)],
        [sin_a + shear_x,  cos_a + shear_y, np.random.uniform(-10, 10)],
        [np.random.uniform(-1e-5, 1e-5), np.random.uniform(-1e-5, 1e-5), 1]
    ])

    # warped = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_REFLECT)
    warped = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    out_path = os.path.join(output_folder, f"homography_{i:03d}.png")
    cv2.imwrite(out_path, warped)