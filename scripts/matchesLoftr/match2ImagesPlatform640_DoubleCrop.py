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
from os import listdir
from os.path import isfile, join
from skimage import transform as trans
import pickle 
from colorama import Fore, Back, Style
import json
import transformations as tf 
from navUtils.navStructures import cameraParams
from PIL import Image

cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

def between(ele, ind):
    return ele[0]<=ind<=ele[1]

def resizeExtractImages(pathFrames):
    videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

    resizeList = [file for file in videoFrames if 'Resize' in file]
    '''--------------------------------------------------------------------------'''
    if not resizeList:
        if not 'google' in videoFrames[0] and  not 'google' in videoFrames[1]:
            print('no map image in root')
            exit()
        
        if 'google' in videoFrames[0]:
            im1 = cv2.imread(pathFrames + videoFrames[1])
            im1 = cv2.resize(im1, [640, 640])
            cv2.imwrite(pathFrames + videoFrames[1][0:-4] +'Resize640.png',im1)
            imMap = cv2.imread(pathFrames + videoFrames[0])

        else:
            im1 = cv2.imread(pathFrames + videoFrames[0])
            im1 = cv2.resize(im1, [640, 640])
            cv2.imwrite(pathFrames + videoFrames[0][0:-4] +'Resize640.png',im1)
            imMap = cv2.imread(pathFrames + videoFrames[1])
    else:
        
        videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and (f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg') and 'google' in f  or 'Resize' in f]
        if 'google' in videoFrames[0]:
            imMap = cv2.imread(pathFrames + videoFrames[0])
            im1 = cv2.imread(pathFrames + videoFrames[1])  
        else:
            im1 = cv2.imread(pathFrames + videoFrames[0])
            imMap = cv2.imread(pathFrames + videoFrames[1])

    
    return im1, imMap

if __name__=='__main__':

    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\matchAsAngleVar2\\2\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\matchAsAngleVar\\6_640x640\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\matchAsAngleVar\\7_640x640\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\matchAsAngleVar3\\1\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\matchAsAngleVar3\\2\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\matchAsAngleVar3\\3\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\15_doubleCrop\\'
    # pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\12\\'
    # pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\9\\'

    usePickPoint = 1
    DebugFlag = 0

    '''--------------------------------------------------------------------------'''
    # init
    if not os.path.exists(pathFrames + '/saveMatches/'):
        os.mkdir(pathFrames + '/saveMatches/')

    pathSaveResize =  pathFrames + '/saveMatchesResize/'    
    pathSave =  pathFrames + '/saveMatches/'    
        
    im1, imMap = resizeExtractImages(pathFrames)  # now we have on folder 3 files, and load resize platform640 image
        
    focalXY = [im1.shape[1], im1.shape[0] ]
    focalMM = [np.NaN, np.NaN ] 
    cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)
    regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag)
    regInc.rootSave = pathSave

    '''--------------------------------------------------------------------------'''
    # Registration
    navParams = {'angle': 0, 'rangeScale':  range(1,2) }
    pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, imMap , [], navParams, indFrame=1)
    regInc.DebugFlag = 0
    pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
    regInc.CorrespondenceDebug(im1, imMap, pts1, pts2, numFig=len(pngInFolder), 
                                title1= 'plat', title2= 'map', saveFig=True)
    plt.close('all')
    '''--------------------------------------------------------------------------'''

    # Crop
    if not usePickPoint: # for crop
        exit()

    imSizeList = range(160,320,320-160-1)

    videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and (f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg') and ('google' in f  or 'Resize' in f)]

    if usePickPoint and not 'crop' in pathFrames:

        for imSize in imSizeList: 
            if 'google' in videoFrames[1]:  # im1 google
                imMap = cv2.imread(pathFrames + videoFrames[1]) # google
                im1 = cv2.imread(pathFrames + videoFrames[0])
                googleName = videoFrames[1]
            else:
                imMap = cv2.imread(pathFrames + videoFrames[0]) # google 
                im1 = cv2.imread(pathFrames + videoFrames[1])
                googleName = videoFrames[0]
            
            pickedPixel = pick_pixel_by_click(np.copy(imMap))
            y0 = max(0,pickedPixel['y']-imSize)
            yEnd = min(imMap.shape[1], pickedPixel['y']+imSize)
            x0 = max(0,pickedPixel['x']-imSize)
            xEnd = min(imMap.shape[0],pickedPixel['x']+imSize)
            imMap = imMap[x0:xEnd, y0:yEnd]
     
            if not os.path.exists(pathFrames + '/crop/'):
                os.mkdir(pathFrames + 'crop')

            cv2.imwrite(pathFrames + 'crop\\1.png',im1)
            cv2.imwrite(pathFrames + 'crop\\' + googleName,imMap)

            regInc.rootSave = pathFrames + 'crop\\' 


            '''--------------------------------------------------------------------------'''
            navParams = {'angle': 0, 'rangeScale':  range(1,2) }
            pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, imMap , [], navParams, indFrame=1)
            regInc.DebugFlag = 0
            pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
            regInc.CorrespondenceDebug(im1, imMap, pts1, pts2, numFig=len(pngInFolder), 
                                        title1= 'plat', title2= 'map', saveFig=True)
            '''--------------------------------------------------------------------------'''
    