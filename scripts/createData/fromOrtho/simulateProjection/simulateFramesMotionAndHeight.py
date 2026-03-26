import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
''' the script simulates the projection of an image as a result of motion and height changes
to understand motion blur'''
# Path to the image
image_path = r'C:\Users\850503\Documents\Almog\data\nav\ortho\2018\smallOrthoEx\smallOrtho.tif'

# Read the image
sourceImage = cv2.imread(image_path)
if sourceImage is None:
    raise FileNotFoundError(f"Image not found at {image_path}")

# Resize the image by a factor of 5
height, width = sourceImage.shape[:2]
im12 = cv2.resize(sourceImage, (width // 5, height // 5), interpolation=cv2.INTER_AREA)

kernelSize = int(1.6/0.2)
# Apply blur filter only on y axis (vertical blur) with kernel size (1, 8)
blurred_y = cv2.blur(sourceImage, (1, kernelSize))


fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(cv2.cvtColor(sourceImage, cv2.COLOR_BGR2RGB))
ax[0].set_title('Original Image')
ax[1].imshow(cv2.cvtColor(im12, cv2.COLOR_BGR2RGB))
ax[1].set_title('Resized Image (1/5)')
ax[2].imshow(cv2.cvtColor(blurred_y, cv2.COLOR_BGR2RGB))
ax[2].set_title('Blurred Image (Vertical Blur)')
plt.show()


# Display each image alone
# plt.figure(figsize=(6, 6))
# plt.imshow(cv2.cvtColor(sourceImage, cv2.COLOR_BGR2RGB))
# plt.title('Original Image')
# plt.axis('off')
# plt.show()

plt.figure(figsize=(6, 6), num=2)
plt.imshow(cv2.cvtColor(im12, cv2.COLOR_BGR2RGB))
plt.title('Resized Image (1/5)')
plt.axis('off')
plt.show()

plt.figure(figsize=(6, 6), num=3)
plt.imshow(cv2.cvtColor(blurred_y, cv2.COLOR_BGR2RGB))
plt.title('Blurred Image (Vertical Blur)')
plt.axis('off')
plt.show()

# Optionally, save the results for verification
cv2.imwrite('sourceImage.jpg', sourceImage)
cv2.imwrite('im12.jpg', im12)
cv2.imwrite('blurred_y.jpg', blurred_y)