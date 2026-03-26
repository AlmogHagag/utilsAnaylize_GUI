'''Run with micromamba testPy11, python 3.11.9, run with cuda'''

import os
os.chdir("..")
import sys
import pickle 
# Main path
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'

sys.path.append(rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.append(rootPath + '/navIAI/')
sys.path.append('C:Users/oper/Documents/Nav/SatelliteMapTranslPix2Pix-GAN/python_for_microscopists-master/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/demo/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/src/')

# from mayavi.mlab import *
from scipy.interpolate import griddata
from cvUtils.basicCVutils import rotate_image
from cvUtils.cameraPose import pick_pixel_by_click
from cvUtils.registration import registration
# from cvUtils.integrationWithSLAM import SlamAnchor
from copy import deepcopy
import torch
import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
# from mpl_toolkits.mplot3d import Axes3D
import copy
# from src.utils.plotting import make_matching_figure 
from src.loftr import LoFTR, default_cfg
# from mapUtils.TFWread import mapInfrastructure
# from navUtils.navStructures import navigation, cameraParams
# from navUtils.debugFun import DebugFrame, PlotTrajectoryOnOrtho, PlotSlamTrajectoryOnOrtho

# import imageio as iio
from os import listdir
from os.path import isfile, join
import numpy.matlib
from skimage import transform as trans
import pickle 
from colorama import Fore, Back, Style
import json
import transformations as tf 
from navUtils.navStructures import cameraParams
from PIL import Image
# from skimage.transform import EuclideanTransform
# from skimage.measure import ransac
# from scipy.ndimage import rotate as rotate_imageSCP
# import time
# from datetime import datetime
cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

def between(ele, ind):
    return ele[0]<=ind<=ele[1]


framePath = 'C:/Users/850503/Documents/Almog/data/kiti/00/image_1/'
root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/'
root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/movies/'


framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\\Qaqun\\8\\'
framePath = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\deepSegmntation\\navSeg\\cyberbee\\trySeg\\match\\'

# framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\\Qaqun\\7\\rigid\\'

# framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\\ARIG_DEMO_260225_00022_20250226093115\\1\\'
# framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\\ARIG_DEMO_260225_00022_20250226093115\\2\\'

usePickPoint = 0


'''--------------------------------------------------------------------------'''
pathFrames = framePath 
if not os.path.exists(pathFrames + '/saveMatches/'):
    os.mkdir(pathFrames + '/saveMatches/')


    
print(os.path.dirname(os.path.abspath(__file__)))
pathSave =  pathFrames + '/saveMatches/'    
DebugFlag = 1
videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' and (f[0:2]=='op' or f[0:3]=='sar')]
videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

'''--------------------------------------------------------------------------'''
im1 = cv2.imread(pathFrames + videoFrames[1])
focalXY = [im1.shape[1], im1.shape[0] ]
focalMM = [np.NaN, np.NaN ] 

configReg = {"loftr": 1,  "AspanFormer": False, "RoMa": False, "useHistory": False, 'loftrWeight': 'outdoor_ds.ckpt'}
cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)
regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag, configReg)

regInc.rootSave = pathSave

pt1List = []
pt2List = []
pickedPixel = []

if usePickPoint:
    imSizeList = range(160,161,1)
    imSizeList = range(320,321,1)
else:
    imSizeList = range(640,641,1)


im1 = cv2.imread(pathFrames + videoFrames[1])
im2 = cv2.imread(pathFrames + videoFrames[0])
# Resize im1 and im2 by a factor of 2 (downscale)
im1 = cv2.resize(im1, (im1.shape[1] // 2, im1.shape[0] // 2), interpolation=cv2.INTER_AREA)
im2 = cv2.resize(im2, (im2.shape[1] // 2, im2.shape[0] // 2), interpolation=cv2.INTER_AREA)

# --- Pick 4 points in each image, save images, calculate homography, and warp im2 to im1 ---

def pick_points(img, n_points=4, window_name="Pick Points"):
    """
    Allows user to pick n_points on the image. Returns list of (x, y) coordinates.
    """
    points = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n_points:
            points.append((x, y))
            cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow(window_name, img)

    clone = img.copy()
    cv2.imshow(window_name, clone)
    cv2.setMouseCallback(window_name, mouse_callback)

    while len(points) < n_points:
        cv2.waitKey(1)
    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.float32)


numPoints = 4
# Pick 6 points in each image
im1_disp = im1.copy()
print("Pick 4 points in image 1")
pts1_manual = pick_points(im1_disp, numPoints, "Pick 4 points in image 1")
pts1_manual = 2*pts1_manual
im1_pts = im1.copy()
for iPt, pt in enumerate(pts1_manual):
    cv2.circle(im1_pts, tuple(int(x) for x in pt), numPoints, (0, 0, 255), -1)
    cv2.putText(im1_pts, str(iPt), (int(pt[0]), int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA) 
cv2.imwrite(os.path.join(pathFrames, 'saveMatches', 'im1_with_points.png'), im1_pts)


im2_disp = im2.copy()
print("Pick 4 points in image 2")
pts2_manual = pick_points(im2_disp, numPoints, "Pick 4 points in image 2")
pts2_manual = 2*pts2_manual
# Save the images with points drawn
im2_pts = im2.copy()
for iPt, pt in enumerate(pts2_manual):
    cv2.circle(im2_pts, tuple(int(x) for x in pt), numPoints, (0, 0, 255), -1)
    cv2.putText(im2_pts, str(iPt), (int(pt[0]), int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

cv2.imwrite(os.path.join(pathFrames, 'saveMatches', 'im2_with_points.png'), im2_pts)

# Calculate homography and warp im2 to im1
if pts1_manual.shape[0] == numPoints and pts2_manual.shape[0] == numPoints:
    H_manual, mask_manual = cv2.findHomography(pts2_manual, pts1_manual, cv2.RANSAC)
    if H_manual is not None:
        
        im2_warped = cv2.warpPerspective(im2, H_manual, (im1.shape[1], im1.shape[0]))
        # Resize im2_warped by a factor of 2 (upscale to original size)
        im2_warped_resized = cv2.resize(im2_warped, (im2_warped.shape[1] * 2, im2_warped.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(pathFrames, 'saveMatches', 'im2_warped_to_im1_resized.png'), im2_warped_resized)
        # cv2.imwrite(os.path.join(pathFrames, 'saveMatches', 'im2_warped_to_im1.png'), im2_warped)
        print("Warped image saved to:", os.path.join(pathFrames, 'saveMatches', 'im2_warped_to_im1.png'))
    else:
        print("Homography calculation failed.")
else:
    print("Not enough points picked for homography.")
