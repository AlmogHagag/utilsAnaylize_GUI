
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

def ExtractImagesGoogleMaps(pathFrames):
    videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']

    resizeList = [file for file in videoFrames if 'Resize' in file]
    '''--------------------------------------------------------------------------'''
    if not resizeList:
        if not 'google' in videoFrames[0] and  not 'google' in videoFrames[1]:
            print('no map image in root')
            exit()
        
        if 'google' in videoFrames[0]:
            im1 = cv2.imread(pathFrames + videoFrames[1])
            # im1 = cv2.resize(im1, [640, 640])
            # cv2.imwrite(pathFrames + videoFrames[1][0:-4] +'Resize640.png',im1)
            imMap = cv2.imread(pathFrames + videoFrames[0])

        else:
            im1 = cv2.imread(pathFrames + videoFrames[0])
            # im1 = cv2.resize(im1, [640, 640])
            # cv2.imwrite(pathFrames + videoFrames[0][0:-4] +'Resize640.png',im1)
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
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\15\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\simplePairs\\13\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\net\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\crop_both_images\\matchAsAngleVar3\\1\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\analyze_crop 1200tp640\\hard\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\\crop_both_images_need_to_run\\matchAsAngleVar2\\1\\'

    # C:\Users\850503\Documents\Almog\data\nav\save\matchSingleParis\PlatformResize640\3_crop_640_large_improve
    # pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\PlatformResize640\\7\\'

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
        
    im1, imMap = ExtractImagesGoogleMaps(pathFrames)  # now we have on folder 3 files, and load resize platform640 image
        
    focalXY = [im1.shape[1], im1.shape[0] ]
    focalMM = [np.NaN, np.NaN ] 
    cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)
    regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag)
    regInc.rootSave = pathSave

    '''--------------------------------------------------------------------------'''
    # Registration
    im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    imMap = cv2.cvtColor(imMap, cv2.COLOR_BGR2GRAY)

    img1_raw = cv2.resize(im1, (int(im1.shape[1]//8*8), int(im1.shape[0]//8*8)))
    img2_raw = cv2.resize(imMap, (imMap.shape[1]//8*8, imMap.shape[0]//8*8))


    cudaAv = False
    if torch.cuda.is_available():
        cudaAv = True
        img1 = torch.from_numpy(img1_raw)[None][None].cuda(0) / 255.
        img2 = torch.from_numpy(img2_raw)[None][None].cuda(0) / 255.
    else:
        img1 = torch.from_numpy(img1_raw)[None][None].cpu() / 255.
        img2 = torch.from_numpy(img2_raw)[None][None].cpu() / 255.

    
    mkpts0, mkpts1, mconf, runTime = regInc.LofterMatchCorrspondenceRunTime(img1, img2, cudaAv)
    regInc.DebugFlag = 1
    H, inliers = cv2.findHomography(mkpts0,mkpts1, method=cv2.RANSAC, ransacReprojThreshold=np.array(img1.shape).max()*0.01)
    inliers = np.bool_(inliers.squeeze())
    fig1SourceRot = regInc.CorrespondenceDebug(im1, imMap, mkpts0[inliers.squeeze(),:],mkpts1[inliers,:], 102, 
                                                forcePlot=True)
                
    numLoop = 50
    listRunTime = []
    for sizeImage in range(100,1000,100):
        sizeImage = int(sizeImage/8)*8
        runTimeSum = 0
        for j in range(numLoop):
            img1 = torch.rand(1, 1, sizeImage, sizeImage).cuda(0)
            img2 = torch.rand(1, 1, sizeImage, sizeImage).cuda(0)
            mkpts0, mkpts1, mconf, runTime = regInc.LofterMatchCorrspondenceRunTime(img1, img2, cudaAv)
            runTimeSum = runTime + runTimeSum
        listRunTime.append([sizeImage,runTimeSum/numLoop])
        
    1
    # regInc.DebugFlag = 0
    # pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
    # regInc.CorrespondenceDebug(im1, imMap, mkpts0, mkpts1, numFig=1, 
    #                             title1= 'plat', title2= 'map', saveFig=True)
    '''--------------------------------------------------------------------------'''
