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
sys.path.append(rootPath + '/deepMatchers/RoMa/')

rootPath2 = 'C:/Users/850503/Documents/Almog/navigation/deepMatchers/RoMa/'
sys.path.append(rootPath2)
sys.path.append(rootPath2 + '/romatch/')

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
sys.path.append('C:/Users/850503/Documents/Almog/IAIProjects/SensorModel/')

from DegradationParams import DegradationParams
from SensorModelImp import DegradeFrame
from romatch.utils.utils import tensor_to_pil

cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)


def between(ele, ind):
    return ele[0]<=ind<=ele[1]

def ExtractImages(pathFrames, matchParms):
    
    videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' or f[-4:]=='jepg' or f[-3:]=='jpg']
    if 'map' in videoFrames[0] or 'Map' in videoFrames[0]:
        ind = 1
        imMap = cv2.imread(pathFrames + videoFrames[0])
    else:
        ind = 0
        imMap = cv2.imread(pathFrames + videoFrames[1])
        
    if matchParms['degradation']:
        im1 = cv2.imread(pathFrames + videoFrames[ind])
        sParams1 = DegradationParams(jsonPath=matchParms['degradationJson']) 
        im1RGB = im1
        if im1.ndim==3:
            im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
        
        im1 = np.array(im1, np.float64)/255
        im1 = DegradeFrame(im1.copy(), sParams1)
        im1 = np.array(im1*255.0, np.uint8)
    else:       
        im1 = cv2.imread(pathFrames + videoFrames[ind])
        im1RGB = im1

    

    return im1, imMap, im1RGB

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
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\finderFail\\20\\'
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\Horizon\\18\\'
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\Horizon\\29\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\1043\\'
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\\simplePairs\\7\\' # fail
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\haza\\3\\'
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\haza\\22\\'
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\\matchSingleParis\\finderFail\\3\\'  # fail
    pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\\matchSingleParis\\analyze_crop 1200tp640\\hard2\\'  # fail
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\matrix\\toSend\\24_11\\Horizon\\21\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\24\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\googleMaps\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\googleMapsMedium\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\googleMapsHard\\206\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\googleMaps\\207\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\failPairsMatrix\\debug-modiin_2025-02-26_1303\\1\\'
    pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\failPairsMatrix\\AleiZahavNightLight_2025\\0\\'

    # pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\failPairsMatrix\\debug-modiin_2025-02-26_1303\\18\\'


    # pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\matrix\\toSend\\hardPairs_25_11_25\\765\\'
    # pathFramesFolder = 'C:\\Users\\850503\\OneDrive - Israel Aerospace Industries\\Documents\\Almog\\data\\nav\\save\\matchSingleParis\\finderFail\\lev\\11\\crop\\'
    # pathFramesFolder = 'C:\\Users\\850503\\Documents\\Almog\\matrix\\toSend\\24_11\\\windowsAndBuldings\\20\\'   # 6, 9, 14 fail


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
        # DegradationParameters_Moderate
        matchParms = {'degradation': 0, 'degradationJson': 'C:/Users/850503/Documents/Almog/IAIProjects/SensorModel/DegradationParameters_High.json'}  # DegradationParameters_High, DegradationParameters_hard
        
        # im1, imMap = ExtractImagesGoogleMaps(pathFrames)  # now we have on folder 3 files, and load resize platform640 image
        im1, imMap, im1RGB = ExtractImages(pathFrames, matchParms) 
        
        focalXY = [im1.shape[1], im1.shape[0] ]
        focalMM = [np.NaN, np.NaN ] 
        cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)
        configRegRoMa = {'RoMa': True, "AspanFormer": False, "loftr": False, "useHistory": False, 'loftrWeight': 'outdoor_ds.ckpt'} #outdoor_ds  ,iaiDegradation, iaiNoDegradation,
        configRegloftr = {'RoMa': False, "AspanFormer": False, "loftr": True, "useHistory": False, 'loftrWeight': 'outdoor_ds.ckpt'} #outdoor_ds  ,iaiDegradation, iaiNoDegradation,
        configRegList = [configRegloftr]
        configRegList = [configRegRoMa, configRegloftr]
        # configReg = {"AspanFormer": False, "useHistory": False, 'loftrWeight': 'iaiNoDegradation.ckpt'} #outdoor_ds  , iaiNoDegradation
        for configReg in configRegList:

            regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag, configReg)
            regInc.rootSave = pathSave

            '''--------------------------------------------------------------------------'''
            # Registration
            navParams = {'angle': 0, 'rangeScale':  range(1,4), 'FOV': 0 , 'saveParis': 0}
            navParams = {'angle': 0, 'rangeScale':  range(2,4), 'FOV': 0 , 'saveParis': 0}
            timeRun, pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, imMap , [], navParams, indFrame=1)
            if configReg['RoMa']:
                np.savez(pathFrames + 'RoMaPt.npz', timeRun, pts1, pts2, inliers)
            else:
                np.savez(pathFrames + 'LOFTR.npz', timeRun, pts1, pts2, inliers)
            
            print('run C:\\Users\\850503\\Documents\\Almog\\navigation\\navIAI\\ayaliysis\\playJustPlay\\loftrVsRoma.py to see results and comapere')
                  
        regInc.DebugFlag = 0
        pngInFolder = [f for f in listdir(pathFrames + '/saveMatches/') if isfile(join(pathFrames + '/saveMatches/', f)) and f[-3:]=='png' ]
        regInc.CorrespondenceDebug(im1, imMap, pts1, pts2, numFig=len(pngInFolder), title1= 'plat', title2= 'map', saveFig=False, forcePlot=False)
        plt.close('all')
        '''--------------------------------------------------------------------------'''

        # Crop
        if not usePickPoint: # for crop
            continue

        imSizeList = range(160, 161, 1)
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
        