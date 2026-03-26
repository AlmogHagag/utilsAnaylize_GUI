'''Run with micromamba testPy11, python 3.11.9, run with cuda'''

import os
os.chdir("..")
import sys

# Main path
rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'

sys.path.insert(1, rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.insert(1, 'C:/Users/850503/Documents/Almog/navigation/navIAI/')
sys.path.append('C:Users/oper/Documents/Nav/SatelliteMapTranslPix2Pix-GAN/python_for_microscopists-master/')
# from mayavi.mlab import *
from scipy.interpolate import griddata
from cvUtils.basicCVutils import rotate_image
from cvUtils.cameraPose import  estimatePointsOnMapUsingProjection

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
from navUtils.navStructures import navigation, cameraParams

# from navUtils.debugFun import DebugFrame, PlotTrajectoryOnOrtho, PlotSlamTrajectoryOnOrtho

from os import listdir
from os.path import isfile, join
import numpy.matlib
from skimage import transform as trans
import pickle 
from colorama import Fore, Back, Style
import json
import transformations as tf 
import time

# from skimage.transform import EuclideanTransform
# from skimage.measure import ransac
# from scipy.ndimage import rotate as rotate_imageSCP
# import time
# from datetime import datetime

cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

'''
The script mimic finder operation.

This script get coorspondence from main navIAI scripts (\\navigation\navIAI\\navScript.py) ( we do not operate registration in this script because
navScript.py crop the image around the desire target, so we use this feature, in order to get good corrspondence.
so after we have corrspondence from navScript.py script we operate transform on the target position (targetPt) on map to platform, to the platform image.

The script save on savePickleFinder folder target pt and platform point, for latter use, like smooth the points position.

In addition, the script can be use by avgPt, which get the save files in savePickleFinder, and operate optical flow between platform images.
this way, we can transform target point by using only registration between past imagess to ortho and the using OPTICAL FLOW to transform 
thouse points to forward platform images.
'''



def between(ele, ind):
    return ele[0]<=ind<=ele[1]

framePath = 'C:/Users/850503/Documents/Almog/data/kiti/00/image_1/'
root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/'
root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/movies/'

# framePath = root + '/minute_5_sec_29_step_1/'
# framePath = root + '/minute_7_sec_24_step_1/'
# framePath = root + '/minute_7_sec_47_step_1/'
# framePath = root + '/minute_8_sec_9_step_1/'
# framePath = root + '/minute_8_sec_32_step_1/'
framePath = root + '/minute_9_sec_2_step_1_ayalize/'
framePath = root + '/minute_8_sec_9_step_1/'

pathOrtho = framePath + '/ortho/'


'''--------------------------------------------------------------------------'''
pathFrames = framePath + '/frames/'
rootSave =  framePath + '/saveMatches/'
if not os.path.exists(framePath + '/saveMatches/'):
    os.mkdir(rootSave)
if not os.path.exists(framePath + '/savePickleFinder/'):
    os.mkdir(framePath + '/savePickleFinder/')
# if not os.path.exists(framePath + '/targetMark/'):
#     os.mkdir(framePath + '/targetMark/')
# if not os.path.exists(framePath + '/createVideo/'):
#     os.mkdir(framePath + '/createVideo/')
    
print(os.path.dirname(os.path.abspath(__file__)))
DebugFlag = 1
fileType = listdir(pathFrames)[0][-4:]
videoFrames = np.sort([int(f[0:-4]) for f in listdir(pathFrames) if isfile(join(pathFrames, f))])
videoFrames =  [str(ele) + fileType  for ele in videoFrames]
videoFrames = ([f for f in listdir(pathFrames) if isfile(join(pathFrames, f))])

'''----------------------------------------------------------------------------'''
# TODO: ADD disk https://github.com/cvlab-epfl/disk, input and outputs
# keypoint ‘heatmaps’ and dense descriptors.

# weightsPath = rootPath + "/LoFTR-master/LoFTR-master/" # LOFTR weight
# lofter = {'default_cfg': default_cfg, 'weightsPath': weightsPath, 'use': True}

# d2NetPath = rootPath + "deepMatchers/d2-net-master/models"
# d2Net = {'weightsPath': d2NetPath, 'use': False}

# pathDedode = rootPath + "/deepMatchers/DeDoDe"
# dedode = {'weightsPath': pathDedode, 'use': False}

# supergluePath = rootPath + '/deepMatchers/SuperGluePretrainedNetwork/models/weights/'
# superglue = {'weightsPath': supergluePath, 'use': False}

# matchesAlgo = {'lofter': lofter, 'd2Net': d2Net, 'dedode': dedode, 'superglue': superglue}
'''--------------------------------------------------------------------------'''
angle = -100
rescale = range(1,5)
im1 = cv2.imread(pathFrames + videoFrames[0])
imNavSize = [im1.shape[0], im1.shape[1]]

# %% '''-------------------------Calib------------------------------------'''
distCoeffs = np.zeros((4,1), np.float64) 
focalLength = [3651.452, 3651.452]
focalLength = [3651, 3651]
sensorSize = [5472*2.41/1000, 3648*2.41/1000] # [13.1875, 8.79168]
diagonalLensAngle = 84
focalLengthMM = ((sensorSize[0]/2)**2+(sensorSize[1]/2)**2)**0.5/np.tan(84/2*np.pi/180)
cameraParamsInc = cameraParams(focalLength, focalLengthMM, imNavSize[1]/2, imNavSize[0]/2, distCoeffs, sensorSize, diagonalLensAngle)
localMapInc = []
regInc = registration(cameraParamsInc, [], [im1.shape[0],im1.shape[1]], rootPath, rootSave, DebugFlag)
regInc.thrRollingHInPixels = 5
regInc.rootSave = rootSave

# %% Display point to track/register 

'''Pick point on ortho and display and save on running frames'''
globalOrtho = cv2.imread( pathOrtho +  'googleMap.png')
indFrame = 331
file = open(framePath + '/Debug/debug' + str(indFrame) + '.p', 'rb')
data = pickle.load(file)   
orthoLast = data['orthoLast']; 
file.close()
        
fig, ax = plt.subplots(1,1, num=2)
ax.imshow(cv2.cvtColor(orthoLast, cv2.COLOR_BGR2RGB))
# targetPt = np.array([355, 181, 1], np.float32)
targetPt =  np.array([177, 40, 1], np.float32)
targetPt =  np.array([205.0, 21.0, 1.0], np.float32)
targetPt =  np.array([642.0, 512.0, 1.0], np.float32)
# targetPt =  np.array([706.0, 661.0, 1.0], np.float32)
# targetPt =  np.array([613.0, 681.0, 1.0], np.float32)

targetPtSource = np.copy(targetPt)
ax.scatter(targetPt[0],targetPt[1], s=10, color=[[1,0.5,0.2]]) 
ax.set_title('orange points')
fig.savefig(framePath + '/targetMark/' + 'ortoMark.png', dpi=400)
# %%

startInd = 331
pnpList = []
anglesList = []

for indFrame in range(startInd, videoFrames.__len__()):
    
    print('indFrame = ', indFrame)
    imNav = cv2.imread(pathFrames + videoFrames[indFrame])
    
    if isfile(framePath + '/debug/debug' + str(indFrame) + '.p'):
        loadTime = time.time()

        file = open(framePath + '/Debug/debug' + str(indFrame) + '.p', 'rb')
        data = pickle.load(file)   
        orthoLast = data['orthoLast']; PtsOrthoLast = data['PtsOrthoLast']; imNavLast = data['imNavLast'];indFrame = data['indFrame']
        ptOnGroundPixelCenter = data['ptOnGroundPixelCenter']; ptOnSourceNavIm = data['ptOnSourceNavIm']; curOrtho = data['localMapInc_mapPatch']
        displacementOrtho = data['displacementOrtho']; slamUTMPos = data['slamUTMPos']; integrationSlam = data['integrationSlam']; 
        anchorStatus = data['anchorStatus']; nav = data['nav']; pixelCutLast = data['pixelCutLast']
        file.close()
        
        if indFrame-startInd>0:
            targetPt[0:2] = targetPt[0:2] + np.array([pixelCutLastFirst[1] - pixelCutLast[1], pixelCutLastFirst[0] - pixelCutLast[0]], np.float32)
            pixelCutLastFirst =  pixelCutLast
        else:
            pixelCutLastFirst =  pixelCutLast
            
            
        fig, ax = plt.subplots(1,1, num=10)
        ax.imshow(cv2.cvtColor(orthoLast, cv2.COLOR_BGR2RGB))
        ax.scatter(PtsOrthoLast[:,0], PtsOrthoLast[:,1], s=10)

        fig, ax = plt.subplots(1,1, num=11)
        ax.imshow(cv2.cvtColor(imNavLast, cv2.COLOR_BGR2RGB))
        ax.scatter(ptOnSourceNavIm[:,0], ptOnSourceNavIm[:,1], s=10)
        
        ptNav = ptOnSourceNavIm
        PtsOrtho = PtsOrthoLast
        pixelCutLast = pixelCutLast
        ROIPixels = int(orthoLast.shape[0]/2)
        mapPatch = globalOrtho[pixelCutLast[0] - ROIPixels :pixelCutLast[0] + ROIPixels,  pixelCutLast[1]-ROIPixels : pixelCutLast[1] + ROIPixels, : ]
        patchPos = [pixelCutLast[1]- ROIPixels, pixelCutLast[0]- ROIPixels] 
        loadTimeEnd = time.time()
        print('loadTime = ', loadTimeEnd-loadTime)
        # fig, ax = plt.subplots(1,1, num=100)
        # ax.imshow(cv2.cvtColor(mapPatch, cv2.COLOR_BGR2RGB))

    else:
        print('No registration you need to run:')
        print('C:/Users/850503/Documents/Almog/navigation/navIAI/navScript.py')
        exit()

    calPtTime = time.time()
    #-- pose by Homography 
    print('PtsOrtho list ', PtsOrtho.shape)
    # ptOnSourceNavIm, PtsOrtho, im2, regInc, imNav, navParams, pt0=[])
    navParams= {'angle': angle}
    ptOnGroundPixelCenter, _ , _, _ = estimatePointsOnMapUsingProjection(PtsOrtho, ptOnSourceNavIm, imNav, regInc, mapPatch, navParams, targetPt)
    print('estimatePointsOnMapUsingProjection = ',time.time() - calPtTime)


    if indFrame ==startInd:
        orthoLastSource = np.copy(orthoLast)
    
    saveImageTime = time.time()
    figTargetPlat, ax = plt.subplots(1,2, num=31)
    ax[0].imshow(cv2.cvtColor(imNav, cv2.COLOR_BGR2RGB))
    # ax.plot(ptOnGroundPixelCenter[0],ptOnGroundPixelCenter[1],'bo')
    ax[0].scatter(ptOnGroundPixelCenter[0],ptOnGroundPixelCenter[1], s=10)
    ax[0].set_title('Hezbollah Drone')
    ax[1].imshow(cv2.cvtColor(orthoLastSource, cv2.COLOR_BGR2RGB))
    ax[1].scatter(targetPtSource[0],targetPtSource[1], s=20)
    ax[1].set_title('Google maps')
    figTargetPlat.savefig(framePath + '/targetMark/' + videoFrames[indFrame], dpi=400)
    print('saveImageTime = ',time.time() - saveImageTime)
    

    file = open(framePath + '/savePickleFinder/' + '/finder_' + videoFrames[indFrame][0:-4] + '.p', 'wb')
    data = {'ptOnGroundPixelCenter': ptOnGroundPixelCenter, 'targetPt': targetPtSource, 
            'pathOrtho': pathOrtho, 'pathFrames': pathFrames, 'fileName':videoFrames[indFrame]}
    pickle.dump(data, file)
    file.close()  
            
    saveImageTime = time.time()
    figTargetPlat, ax = plt.subplots(1,1, num=32)
    ax.imshow(cv2.cvtColor(imNav, cv2.COLOR_BGR2RGB))
    ax.scatter(ptOnGroundPixelCenter[0],ptOnGroundPixelCenter[1], s=10)
    ax.set_title('Hezbollah Drone')
    figTargetPlat.savefig(framePath + '/targetMark/' + videoFrames[indFrame], dpi=400)
    print('saveImageTime = ',time.time() - saveImageTime)
    plt.close('all')
    


print('run avgPt.py')

# ffmpeg -framerate 30 -start_number 12 -i smooth_%05d.png -c:v libx264 -pix_fmt yuv420p output.avi


def createVideo(framesPath):
    
    # ffmpeg -framerate 12 -i  %05d.png -c:v libx264 -pix_fmt yuv420p output.mp4
    print('ffmpeg')
    print('ffmpeg')
    print('ffmpeg')
    print('ffmpeg')
    print('create frames with padding then run mmpeg')
    print('ffmpeg -framerate 12 -i  %05d.png -c:v libx264 -pix_fmt yuv420p output.mp4')

    framesPath = framePath + '/targetMark/'
    ortho = cv2.imread(framesPath + 'ortoMark.png')
    videoFrames = [f for f in listdir(framesPath) if isfile(join(framesPath, f)) and f[0:4]!='orto' and f[0]=='0'  and f!='video.avi' ]
    videoFramesInd = np.argsort([int(f[0:-4]) for f in listdir(framesPath) if isfile(join(framesPath, f))  and f[0:4]!='orto' and f[0]=='0' and f!='video.avi' ])
    imNav = cv2.imread(framesPath + videoFrames[0])
    orthoVideo = cv2.resize(ortho, (imNav.shape[1], imNav.shape[0]))
    
    
    # choose codec according to format needed
    video_dim = (imNav.shape[0], imNav.shape[1])
    
    filename = framePath + '/createVideo/'
    # vidwriter = cv2.VideoWriter(framesPath+"output2.avi", 0, 1, video_dim)  
    for indFrame in videoFramesInd:
        imNav = cv2.imread(framesPath + videoFrames[indFrame])
        frameVideo = np.concatenate ((orthoVideo, imNav), axis=1)
        cv2.imwrite(filename + videoFrames[indFrame][0:-4].zfill(5) + '.png', frameVideo)
        # vidwriter.write(imNav)
        print(indFrame)



# createVideo(framePath + '/pdr/')
