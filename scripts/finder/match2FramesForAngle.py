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

for step in range(10,175,10):
    print(step)
    if not os.path.exists(framePath + '/ptResults/' + str(step)):
        os.mkdir(framePath + '/ptResults/'+ str(step))
        
    anglesList = []
    for ii in range(200, videoFrames.__len__()-step, step):
        for angle in range(0,1):  # = -6
            rescale = range(1,3)
            pt1List = []
            pt2List = []
            if not pt2List:
                
                im1 = cv2.imread(pathFrames + videoFrames[ii])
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
            regInc.CorrespondenceDebug(im1, im2, pts1, pts2, numFig=angle, title1='', title2='', saveFig=True)
              
            pt1List.append(pts1)
            pt2List.append(pts2)
        
        
        pt1List = np.array([pt for lPt in pt1List for pt in lPt], np.float32)
        pt2List = np.array([pt for lPt in pt2List for pt in lPt], np.float32)

        F, mask = cv2.findFundamentalMat(pt1List, pt2List, cv2.FM_RANSAC)
        E, Emask = cv2.findEssentialMat (pt1List, pt2List, regInc.mKcam)
        
        scale, R, t, inliers = cv2.recoverPose(E, pt1List, pt2List, regInc.mKcam) 
        angles = rotationMatrixToEulerAngles(R)*180/np.pi
        data = {'pt1List': pt1List, 'pt2List': pt2List, 'fileName1':  videoFrames[ii], 'fileName2':  videoFrames[ii+step], 'angles': angles}
        file = open(framePath + '/ptResults/' + str(step) + '/ptCorrspondence_' + str(videoFrames[ii][:-4]) + '_' + str(videoFrames[ii+step][:-4])  +'.p', 'wb')
        pickle.dump(data, file)
        file.close()  

        anglesList.append(angles)

    if anglesList.__len__()>0:
        stepList.append(step)    
        anglesListMean.append(np.array(anglesList).mean(axis=0))
        anglesListVar.append(np.array(anglesList).std(axis=0))
    



anglesArraytMean = np.array(anglesListMean)
anglesArrayVar = np.array(anglesListVar)

fig, ax = plt.subplots(1,1,num=1)
ax.errorbar(stepList, anglesArraytMean[:,0], yerr=anglesArrayVar[:,0])

fig, ax = plt.subplots(1,1,num=2)

ax.errorbar(stepList, anglesArraytMean[:,1], anglesArrayVar[:,1], ecolor='r')


fig, ax = plt.subplots(1,1,num=3)
ax.errorbar(stepList, anglesArraytMean[:,2], anglesArrayVar[:,2], ecolor='r')

m,b = np.polyfit(stepList[0:-4], anglesArraytMean[0:-4,1], 1)
m*200+b
