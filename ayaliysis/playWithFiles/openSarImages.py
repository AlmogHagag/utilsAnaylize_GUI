import cv2
import numpy as np
from os import listdir
from os.path import isfile, join
from PIL import Image
import imageio
import os
import matplotlib.pyplot as plt


i_im = 0
root = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/AOI_11_Rotterdam/'
optic_dir = root + '/RGB'
sar_dir = root + '/sar/'
    
sar_fnames = os.listdir(sar_dir)
optic_fnames = os.listdir(optic_dir)

optic_path = f'{optic_dir}/{optic_fnames[i_im]}'
print('optic_path = ', optic_path)
sar_path = f'{sar_dir}/{sar_fnames[i_im]}'
print('sar_path = ', sar_path)



img1 = cv2.imread(sar_path, cv2.IMREAD_UNCHANGED) # queryImage
print(img1.shape)   # 4 channels: four polarizations (HH, HV, VH, and VV)
print(type(img1))
img2 = cv2.imread(optic_path, cv2.IMREAD_UNCHANGED) # trainImage
print(img2.shape)   # 3 channels:   RGB
print(type(img2))


# Average dimensions
img1 = img1.mean(axis=2)
print(img1.shape) 
# img2 = img2.mean(axis=2)
# print(img2.shape)


figSar, axSar = plt.subplots(1, 1, num=1, figsize=(20,10))
axSar.imshow(img1, cmap='gray')
axSar.set_title('SAR')


figRGB, axRGB = plt.subplots(1, 1, num=91)
axRGB.imshow(img2)
axRGB.set_title('RGB')
plt.show()