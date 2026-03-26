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
import re

cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

def between(ele, ind):
    return ele[0]<=ind<=ele[1]

def ExtractImages(pathFrames):
    videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']
    im1 = cv2.imread(pathFrames + videoFrames[1])
    imMap = cv2.imread(pathFrames + videoFrames[0])

    return im1, imMap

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
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\\crop_both_images_need_to_run\\matchAsAngleVar2\\1\\'
    pathFrames = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\Horizon\\13\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\Horizon\\36\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\Horizon\\33\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\Horizon\\111111\\38\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\finderFail\\20\\'
    
    # pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\lev\\net\\'
    # pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\\simplePairs\\8\\'
    # pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\'

    folderList = [folder_  for folder_ in os.listdir(pathFramesFolder) if os.path.isdir(pathFramesFolder  + folder_) and folder_!='saveMatches']
    if not folderList:
        if pathFramesFolder[-2:]=='\\':
            pathFramesFolder = pathFramesFolder[-2:]
        indices = [i for i, char in enumerate(pathFramesFolder) if char == '\\']
        folderList = [pathFramesFolder[indices[-2]:-1]]
        pathFramesFolder = pathFramesFolder[0:indices[-2]] 
        
    usePickPoint = 0
    DebugFlag = 0
            
    for folderList_ in folderList:
        
        pathFrames =  pathFramesFolder + folderList_ + '\\'
        print(pathFrames)
        '''--------------------------------------------------------------------------'''
        # init
        if not os.path.exists(pathFrames + '/saveMatches/'):
            os.mkdir(pathFrames + '/saveMatches/')

        pathSaveResize =  pathFrames + '/saveMatchesResize/'    
        pathSave =  pathFrames + '/saveMatches/'    
            
        # im1, imMap = ExtractImagesGoogleMaps(pathFrames)  # now we have on folder 3 files, and load resize platform640 image
        im1, imMap = ExtractImages(pathFrames) 
        
        focalXY = [im1.shape[1], im1.shape[0] ]
        focalMM = [np.NaN, np.NaN ] 
        cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)
        regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag)
        regInc.rootSave = pathSave

        '''--------------------------------------------------------------------------'''
        # Registration
        navParams = {'angle': 0, 'rangeScale':  range(1,2), 'FOV': 0 }
        if imMap.shape[1]>im1.shape[1]:
            pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, imMap , [], navParams, indFrame=1)
        else:
            pts1, pts2, inliers = regInc.lofterExtractMatchs(imMap, im1 , [], navParams, indFrame=1)

        regInc.DebugFlag = 0
        pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
        regInc.CorrespondenceDebug(im1, imMap, pts1, pts2, numFig=len(pngInFolder), 
                                    title1= 'plat', title2= 'map', saveFig=True)
        plt.close('all')
        '''--------------------------------------------------------------------------'''

        # Crop
        if not usePickPoint: # for crop
            continue

        imSizeList = range(160,161,1)
        # imSizeList = range(320,321,1)

        videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and (f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg')]

        if usePickPoint: #and not 'crop' in pathFrames:

            for imSize in imSizeList: 
                
                # if imMap.shape[1]/2<im1.shape[1]:
                # pickedPixel = pick_pixel_by_click(np.copy(im1))
                # y0 = max(0,pickedPixel['y']-imSize)
                # yEnd = min(im1.shape[1], pickedPixel['y']+imSize)
                # x0 = max(0,pickedPixel['x']-imSize)
                # xEnd = min(im1.shape[0],pickedPixel['x']+imSize)
                # im1 = im1[x0:xEnd, y0:yEnd]
                    
                pickedPixel = pick_pixel_by_click(np.copy(imMap))
                y0 = max(0,pickedPixel['y']-imSize)
                yEnd = min(imMap.shape[1], pickedPixel['y']+imSize)
                x0 = max(0,pickedPixel['x']-imSize)
                xEnd = min(imMap.shape[0],pickedPixel['x']+imSize)
                imMap = imMap[x0:xEnd, y0:yEnd]
            

                # pickedPixel = pick_pixel_by_click(np.copy(im1))
                # y0 = max(0,pickedPixel['y']-imSize)
                # yEnd = min(im1.shape[1], pickedPixel['y']+imSize)
                # x0 = max(0,pickedPixel['x']-imSize)
                # xEnd = min(im1.shape[0],pickedPixel['x']+imSize)
                # im1 = im1[x0:xEnd, y0:yEnd]
            
                if not os.path.exists(pathFrames + '/crop/'):
                    os.mkdir(pathFrames + 'crop')

                cv2.imwrite(pathFrames + 'crop\\0.png',im1)
                cv2.imwrite(pathFrames + 'crop\\1.png',imMap)

                regInc.rootSave = pathFrames + 'crop\\' 


                '''--------------------------------------------------------------------------'''
                navParams = {'angle': 0, 'rangeScale':  range(1,4), 'FOV': 0}
                if imMap.shape[1]>im1.shape[1]:
                    pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, imMap , [], navParams, indFrame=1)
                else:
                    pts1, pts2, inliers = regInc.lofterExtractMatchs(imMap, im1 , [], navParams, indFrame=1)
            
                regInc.DebugFlag = 0
                pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
                regInc.CorrespondenceDebug(im1, imMap, pts1, pts2, numFig=len(pngInFolder), 
                                            title1= 'plat', title2= 'map', saveFig=True)
                plt.close('all')
                '''--------------------------------------------------------------------------'''
        