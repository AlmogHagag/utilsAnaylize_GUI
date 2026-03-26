import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


root = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/frames/'

# ./../../dataset/droneDataSet//image_0/00015.png
# x = 717.350891
# y = 327.812866
# 3D pt = 0.213481,0.030547,0.960089
# ./../../dataset/droneDataSet//image_0/00033.png
# x = 720.475708
# y = 363.621613
# 3D pt = 0.213481,0.030547,0.960089



I10 = cv2.imread(root + '00015.png')
fig, ax = plt.subplots(1,1, num=10)
ax.imshow(I10)
ax.plot(717, 327, 'r.')


I30 = cv2.imread(root + '00033.png')
fig, ax = plt.subplots(1,1, num=30)
ax.imshow(I30)
ax.plot(720, 363, 'r.')



# I38 = cv2.imread(root + '00038.png')

I42 = cv2.imread(root + '00078.png')
fig, ax = plt.subplots(1,1, num=42)
ax.imshow(I42)
ax.plot(67, 393, 'r.')

