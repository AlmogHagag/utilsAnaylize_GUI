'''Run with micromamba testPy11, python 3.11.9, run with cuda'''

import os
os.chdir("..")
import sys
import pickle 
# Main path
rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'

sys.path.insert(1, rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.insert(1, 'C:/Users/850503/Documents/Almog/navigation/navIAI/')
sys.path.append('C:Users/oper/Documents/Nav/SatelliteMapTranslPix2Pix-GAN/python_for_microscopists-master/')
# from mayavi.mlab import *
from scipy.interpolate import griddata
from cvUtils.basicCVutils import rotate_image
from cvUtils.cameraPose import pick_pixel_by_click
from cvUtils.registration import registration
from copy import deepcopy
import torch
import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import copy
from src.loftr import LoFTR, default_cfg
# from mapUtils.TFWread import mapInfrastructure
# from navUtils.debugFun import DebugFrame, PlotTrajectoryOnOrtho, PlotSlamTrajectoryOnOrtho
# import kornia.geometry.epipolar.sampson_epipolar_distance as sampson_epipolar_distance
import kornia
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
import math
# from datetime import datetime
cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

def between(ele, ind):
    return ele[0]<=ind<=ele[1]

# Calculates rotation matrix to euler angles
# The result is the same as MATLAB except the order
# of the euler angles ( x and z are swapped ).
def rotationMatrixToEulerAngles(R) :
 
 
    sy = math.sqrt(R[0,0] * R[0,0] +  R[1,0] * R[1,0])
 
    singular = sy < 1e-6
 
    if  not singular :
        x = math.atan2(R[2,1] , R[2,2])
        y = math.atan2(-R[2,0], sy)
        z = math.atan2(R[1,0], R[0,0])
    else :
        x = math.atan2(-R[1,2], R[1,1])
        y = math.atan2(-R[2,0], sy)
        z = 0
 
    return np.array([x, y, z])


framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/angleAnaylsis/'

'''--------------------------------------------------------------------------'''
pathFrames = framePath 
if not os.path.exists(framePath + '/saveMatches/'):
    os.mkdir(framePath + '/saveMatches/')
if not os.path.exists(framePath + '/ptResults/'):
    os.mkdir(framePath + '/ptResults/')

    
print(os.path.dirname(os.path.abspath(__file__)))
pathSave =  framePath + '/saveMatches/'    
videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' ]

'''----------------------------------------------------------------------------'''
# TODO: ADD disk https://github.com/cvlab-epfl/disk, input and outputs
# keypoint ‘heatmaps’ and dense descriptors.
rootPath = 'C:/Users/850503/Documents/Almog/navigation'
weightsPath = rootPath + "/LoFTR-master/LoFTR-master/" # LOFTR weight
lofter = {'default_cfg': default_cfg, 'weightsPath': weightsPath, 'use': True}

d2NetPath = rootPath + "deepMatchers/d2-net-master/models"
d2Net = {'weightsPath': d2NetPath, 'use': False}

pathDedode = rootPath + "/deepMatchers/DeDoDe"
dedode = {'weightsPath': pathDedode, 'use': False}

supergluePath = rootPath + '/deepMatchers/SuperGluePretrainedNetwork/models/weights/'
superglue = {'weightsPath': supergluePath, 'use': False}

matchesAlgo = {'lofter': lofter, 'd2Net': d2Net, 'dedode': dedode, 'superglue': superglue}
'''--------------------------------------------------------------------------'''

DebugFlag = 0

im1 = cv2.imread(pathFrames + videoFrames[0])

focalXY = [im1.shape[1], im1.shape[0] ]
focalMM = [np.NaN, np.NaN ] 
cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)


regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag)
regInc.rootSave = pathSave
anglesList = []
stepList = []
anglesListMean = []    
anglesListVar = []
step_dict = {}
anglesList_ = []
ptNum_ = []
for ii in range(100, 180,4): #videoFrames.__len__(), 10):
    
    
    if not os.path.exists(framePath + '/ptResults/' + str(ii)):
        os.mkdir(framePath + '/ptResults/'+ str(ii))
    regInc.rootSave = framePath + '/ptResults/'+ str(ii) + '/'
    
    ptNum = []
    anglesList = []
    # for ii in range(100, videoFrames.__len__()-step, step):
    for step in range(60,240,10):
        print(step)
        
        angle = 0
        rescale = range(1,3)

            
        im1 = cv2.imread(pathFrames + videoFrames[ii])
        if ii+step>videoFrames.__len__():
            print('skip')
            continue
        
        im2 = cv2.imread(pathFrames + videoFrames[ii+step])
        
        if DebugFlag:
            figMap, ax = plt.subplots(1, 2, num=98)
            ax[0].imshow(cv2.cvtColor(im1, cv2.COLOR_BGR2RGB))
            ax[0].set_title('im' + str(ii))
            ax[1].imshow(cv2.cvtColor(im2, cv2.COLOR_BGR2RGB))
            ax[1].set_title('im' +  str(ii+step))
            plt.show()
                
        regInc.DebugFlag = 0
        navParams = {'angle': angle, 'rangeScale': rescale }
        pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, im2, [], navParams, indFrame=1)
        
        regInc.DebugFlag = 0
        regInc.CorrespondenceDebug(im1, im2, pts1, pts2, numFig=step, title1='', title2='', saveFig=True)
            

        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)
        E, Emask = cv2.findEssentialMat (pts1, pts2, regInc.mKcam)
        
        scale, R, t, inliers = cv2.recoverPose(E, pts1, pts2, regInc.mKcam) 
        angles = rotationMatrixToEulerAngles(R)*180/np.pi
        anglesList.append(angles)
        ptNum.append(np.sum(mask))

        # pts1torch = torch.from_numpy(pt1List).float().unsqueeze(0)  # Shape: (B=1, N=3, 2)
        # pts2torch = torch.from_numpy(pt2List).float().unsqueeze(0)  # Shape: (B=1, N=3, 2)
        # Ftorch = torch.from_numpy(F).float().unsqueeze(0)    

        # if step_dict.get(ii).get(step) is None:
        #     step_dict[ii][step] = []
        #     step_dict[ii][step] = kornia.geometry.epipolar.sampson_epipolar_distance(pts1torch, pts2torch,Ftorch).numpy()
            
        #     step_dict[ii][step] = np.sum(mask)/mask.shape[0] if mask.shape[0]>35 else 0 
        # else:
        #     step_dict[ii][step] = np.concatenate((step_dict[step], kornia.geometry.epipolar.sampson_epipolar_distance(pts1torch, pts2torch,Ftorch).numpy()))
        #     step_dict[ii][step] = np.sum(mask)/mask.shape[0] if mask.shape[0]>35 else 0

        # data = {'pt1List': pt1List, 'pt2List': pt2List, 'fileName1':  videoFrames[ii], 'fileName2':  videoFrames[ii+step], 'angles': angles}
        # file = open(framePath + '/ptResults/' + str(step) + '/ptCorrspondence_' + str(videoFrames[ii][:-4]) + '_' + str(videoFrames[ii+step][:-4])  +'.p', 'wb')
        # pickle.dump(data, file)
        # file.close()  

    anglesList_.append(np.array(anglesList))
    ptNum_.append(np.array(ptNum))


temp = 0
count = 0
for pt in anglesList_[0:18]:
    temp = temp + pt
    count = count + 1
    print(count)
temp = temp/anglesList_.__len__()

temp1 = 0
for pt in ptNum_[0:18]:
    temp1 = temp1 + pt
temp1 = temp1/ptNum_.__len__()

fig, ax = plt.subplots(1,1,num=1)
ax.plot(temp1)

fig, ax = plt.subplots(1,1,num=1)
ax.set_title('num of matches vs Angle between images')
ax.plot(np.abs(temp).max(axis=1), temp1,'.')


x = np.abs(temp).max(axis=1)
y = temp1
ind = x<np.sort(x)[-2]
y = y[ind]
x = x[ind]
# m,b = np.polyfit(x,y, 2)
p = np.poly1d( np.polyfit(x, y, 3))

t = np.linspace(x[0], np.sort(x)[-1], 250)

# Plotting our polynomial function
fig, ax = plt.subplots(1,1,num=10)
ax.set_title('Num of matches vs Angle between images')
ax.plot(x, y, 'o', t, p(t), '-')
ax.show()


points = np.abs(np.array([np.abs(temp[i,1:3])   for i in range(temp.shape[0])], np.float32))
ind = points.max(axis=1)<38
points = points[ind,:]
values = temp1[ind]

# Create a grid where you want to interpolate
grid_x, grid_y = np.mgrid[0:40, 0:40]  # 100x100 grid over the domain [0,1]x[0,1]

# Perform interpolation
grid_z = griddata(points, values, (grid_x, grid_y), method='cubic')

# Plot the result
fig, ax = plt.subplots(1,1,num=102)
ax.set_title('Num of matches vs 2 Angles ')
plt.imshow(grid_z.T, extent=(0, 35, 0, 35), origin='lower')
plt.scatter(points[:, 0], points[:, 1], c=values, edgecolor='black')
plt.colorbar()
plt.show()