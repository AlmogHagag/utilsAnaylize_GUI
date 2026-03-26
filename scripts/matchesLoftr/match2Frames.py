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





framePath = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\MLT\\\Qaqun\\8\\saveMatches\\warpMatch\\'

# C:\Users\850503\Documents\Almog\navigation\navIAI\scripts\matchFrames\matchByClickPt.py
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

if usePickPoint and not 'crop' in pathFrames:

    for imSize in imSizeList: 
            
        im1 = cv2.imread(pathFrames + videoFrames[1])
        im2 = cv2.imread(pathFrames + videoFrames[0])
        
        pickedPixel = pick_pixel_by_click(np.copy(im1))
        y0 = max(0,pickedPixel['y']-imSize)
        yEnd = min(im1.shape[1], pickedPixel['y']+imSize)
        x0 = max(0,pickedPixel['x']-imSize)
        xEnd = min(im1.shape[0],pickedPixel['x']+imSize)
        im1_ = im1[x0:xEnd, y0:yEnd]
        
        pickedPixel = pick_pixel_by_click(np.copy(im2))
        y0 = max(0,pickedPixel['y']-imSize)
        yEnd = min(im2.shape[1], pickedPixel['y']+imSize)
        x0 = max(0,pickedPixel['x']-imSize)
        xEnd = min(im2.shape[0],pickedPixel['x']+imSize)
        im2_ = im2[x0:xEnd, y0:yEnd]

     
        im1 = cv2.cvtColor(im1_, cv2.COLOR_BGR2RGB)
        im2 = cv2.cvtColor(im2_, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(im1)
        if not os.path.exists(pathFrames + '/crop/'):
            os.mkdir(pathFrames + 'crop')
        image.save(pathFrames + 'crop\\' + videoFrames[1])
        image = Image.fromarray(im2)
        image.save(pathFrames + 'crop\\' + videoFrames[0])
        pathFrames = pathFrames + 'crop\\'
        if not os.path.exists(pathFrames + '/saveMatches/'):
             os.mkdir(pathFrames + '/saveMatches/')
        regInc.rootSave = pathFrames + '/saveMatches/'

usePickPoint = 0

for imSize in imSizeList: 
    
    im1 = cv2.imread(pathFrames + videoFrames[1])
    im2 = cv2.imread(pathFrames + videoFrames[0])   
    
    print('resize')
    print('resize')
    print('resize')
    print('resize')
    print('resize')
    # im2 = cv2.resize(im2, (im1.shape[1], im1.shape[0]))
    figMap, ax = plt.subplots(1, 2, num=98)
    ax[0].set_title('im1')
    ax[0].imshow(cv2.cvtColor(im1, cv2.COLOR_BGR2RGB))
    ax[1].set_title('im2')
    ax[1].imshow(cv2.cvtColor(im2, cv2.COLOR_BGR2RGB))
    plt.show()
    if usePickPoint:
        if pickedPixel==[]:
            pickedPixel = pick_pixel_by_click(np.copy(im1))
            
        y0 = max(0,pickedPixel['y']-imSize)
        yEnd = min(im1.shape[1], pickedPixel['y']+imSize)
        
        x0 = max(0,pickedPixel['x']-imSize)
        xEnd = min(im1.shape[0],pickedPixel['x']+imSize)
        
        im1_ = im1[x0:xEnd, y0:yEnd]
    else:
        im1_ = im1
    '''--------------------------------------------------------------------------'''
    rescale = range(1,5)
    angle = 0

    navParams = {'angle': angle, 'rangeScale': rescale, 'FOV': 0 ,'saveParis': 0}
    runTimeLofterExtractMatchs, pts1, pts2, inliers = regInc.lofterExtractMatchs(im1_, im2, [], navParams, indFrame=1)
    
    regInc.DebugFlag = 0
    pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
    regInc.CorrespondenceDebug(im1_, im2, pts1[::1,:], pts2[::1,:], numFig=framePath.split('\\')[-2], 
                               title1= videoFrames[1] + ', ' + str(2*imSize), title2= videoFrames[0], saveFig=True, forcePlot=1)
    
    pt1List.append(pts1)
    pt2List.append(pts2)
    
    # Estimate rigid transformation (Euclidean: rotation + translation, no scale)
    if pts1.shape[0] >= 2 and pts2.shape[0] >= 2:
        # pts1 and pts2 must be float32 and Nx2
        pts1_rigid = pts1.astype(np.float32)
        pts2_rigid = pts2.astype(np.float32)
        # Use cv2.estimateAffinePartial2D for rigid (Euclidean) transform
        M, inliers_rigid = cv2.estimateAffinePartial2D(pts1_rigid, pts2_rigid, method=cv2.RANSAC)
        if M is not None:
            plt.close('all')
            im1_rigid = cv2.warpAffine(im1_, M, (im2.shape[1], im2.shape[0]))
            # Compute the corners of the original image
            h1, w1 = im1_.shape[:2]
            corners = np.array([
                [0, 0],
                [w1 - 1, 0],
                [w1 - 1, h1 - 1],
                [0, h1 - 1]
            ], dtype=np.float32)
            # Transform corners using the affine matrix
            corners_trans = cv2.transform(np.array([corners]), M)[0]
            all_corners = np.vstack((corners, corners_trans))
            [x_min, y_min] = np.floor(all_corners.min(axis=0)).astype(int)
            [x_max, y_max] = np.ceil(all_corners.max(axis=0)).astype(int)
            # Compute translation to keep all content
            tx = -x_min if x_min < 0 else 0
            ty = -y_min if y_min < 0 else 0
            # Update affine matrix to include translation
            M_full = M.copy()
            M_full[:, 2] += [tx, ty]
            out_w = x_max - x_min + 1
            out_h = y_max - y_min + 1
            im1_rigid_full = cv2.warpAffine(im1_, M_full, (out_w, out_h))
            
            # plt.figure(); plt.imshow(cv2.cvtColor(im1_rigid_full, cv2.COLOR_BGR2RGB)); plt.title('Rigid aligned (full view)'); plt.show()
            os.makedirs(os.path.join(framePath, 'rigid'), exist_ok=True)
            cv2.imwrite(os.path.join(framePath, 'rigid', f'wwarped_{videoFrames[1]}'), im1_rigid_full)
            cv2.imwrite(os.path.join(framePath, 'rigid', 'sourceImage.png'), im2)
            # plt.figure(); plt.imshow(cv2.cvtColor(im1_rigid, cv2.COLOR_BGR2RGB)); plt.title('Rigid aligned im1_'); plt.show()
            
            runTimeLofterExtractMatchs, pts1, pts2, inliers = regInc.lofterExtractMatchs(im1_rigid_full, im2, [], navParams, indFrame=1)
            regInc.rootSave = pathFrames + 'rigid'

            regInc.DebugFlag = 0
            pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + 'rigid/saveMatches/', f)) and f[-3:]=='png' ]
            regInc.CorrespondenceDebug(im1_rigid_full, im2, pts1[::1,:], pts2[::1,:], numFig=framePath.split('\\')[-2], 
                                    title1= videoFrames[1] + ', ' + str(2*imSize), title2= videoFrames[0], saveFig=True, forcePlot=1)
            
        else:
            print("Rigid transformation calculation failed.")
    else:
        print("Not enough points for rigid transformation.")
    
    
    
    
    
    
    
    
    
    
    # Calculate homography using matched points
    if pts1.shape[0] >= 70 and pts2.shape[0] >= 70:
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC)
        if H is not None:
            im1_warped = cv2.warpPerspective(im1_, H, (im2.shape[1], im2.shape[0]))
            # Optionally save or display the warped image
            cv2.imwrite(os.path.join(framePath,  'rigid' , f'wwarped_{videoFrames[1]}'), im1_warped)
            # plt.figure(); plt.imshow(cv2.cvtColor(im1_warped, cv2.COLOR_BGR2RGB)); plt.title('Warped im1_'); plt.show()
        else:
            print("Homography calculation failed.")
    else:
        print("Not enough points for homography.")
    
    
    plt.close('all')
   