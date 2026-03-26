'''Run with micromamba testPy11, python 3.11.9, run with cuda'''

import os
os.chdir("..")
import sys
import pickle 
from scipy.io import savemat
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

'''
Match SAR to RGB roterdam images
'''
cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

def between(ele, ind):
    return ele[0]<=ind<=ele[1]

root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/'
root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/movies/'

# framePath = root + '/minute_5_sec_29_step_1/'
# framePath = root + '/minute_7_sec_24_step_1/'
# framePath = root + '/minute_7_sec_47_step_1/'
# framePath = root + '/minute_8_sec_9_step_1/'
# framePath = root + '/minute_8_sec_32_step_1/'
# framePath = root + '/minute_9_sec_2_step_1_ayalize/'
# framePath = 'C:/Users/850503/Documents/Almog/data/kiti/00/image_1/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/1/'   # good
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/10/'  # good
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/50/'  # good
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/150/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/230/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/400/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/440/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/470/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/20/'
framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/pathEstim/4almog/Ramon/'
framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/pathEstim/4almog/TA/'

'''--------------------------------------------------------------------------'''
pathFrames = framePath + '/OP/frames/8m/'
pathSARFrames = framePath + '/SAR/frames/8m/'

framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/AOI_11_Rotterdam/'
pathFramesRGB = framePath + '/RGB/'
pathSARFrames = framePath + '/sar/'

if not os.path.exists(framePath + '/saveMatches/'):
    os.mkdir(framePath + '/saveMatches/')
if not os.path.exists(framePath + '/ptResults/'):
    os.mkdir(framePath + '/ptResults/')

    
print(os.path.dirname(os.path.abspath(__file__)))
pathSave =  framePath + '/saveMatches/'    
DebugFlag = 1
videoFramesSAR = [f for f in listdir(pathSARFrames) if isfile(join(pathSARFrames, f)) and f[-3:]=='tif']
videoFramesRGB = [f for f in listdir(pathFramesRGB) if isfile(join(pathFramesRGB, f)) and f[-3:]=='tif']

'''----------------------------------------------------------------------------'''
# TODO: ADD disk https://github.com/cvlab-epfl/disk, input and outputs
# keypoint ‘heatmaps’ and dense descriptors.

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
frameResults = {'pt1List': [], 'pt2List': [], 'frameName': [], 'pickedPixel': []}

im2 = cv2.imread(pathSARFrames +videoFramesSAR[0], cv2.IMREAD_UNCHANGED) 

regInc = registration([], [], [im2.shape[0],im2.shape[1]],rootPath, pathSave,DebugFlag)
regInc.rootSave = pathSave
camera_matrix = np.array([   [2*im2.shape[1]/2, 0, im2.shape[1]/2]   , [0, 2*im2.shape[1]/2, im2.shape[0]/2], [0.0, 0.0, 1]])

for indCount, frameName in enumerate(videoFramesSAR):

    doAgain = 0
    pt1List = []
    pt2List = []
    file_path = framePath + '/params.txt'
    for angle in range(0,1):   # = -6
        
        rescale = range(1,3)
        
        if not pt2List:
            img1 = cv2.imread(pathFramesRGB + videoFramesRGB[indCount])
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

            img2 = cv2.imread(pathSARFrames + videoFramesSAR[indCount], cv2.IMREAD_UNCHANGED) 
            img2 = img2.mean(axis=2)
            img2 = 255.0*img2/img2.max()
            img2 = img2.astype('int8')
            figMap, ax = plt.subplots(1, 2, num=98)
            ax[0].imshow(img1)
            ax[0].set_title('imNav')
            ax[1].imshow(img2)
            ax[1].set_title('SAR')
            plt.show()

        navParams = {'angle': angle, 'rangeScale': rescale }
        
        regInc.DebugFlag = 0
        pts1, pts2, inliers = regInc.lofterExtractMatchs(img1, img2, [], navParams, 1, rescale)
        regInc.DebugFlag = 1
        plt.close('all')
        indexIm = str(indCount) + '__' + frameName[frameName.find('s')+1:frameName.find('.')]
        print(indexIm)

        regInc.CorrespondenceDebug(img1.astype('uint8'), img2.astype('uint8'), pts1, pts2, numFig=indexIm, title1='', title2='', saveFig=True)

        pt1List.append(pts1)
        pt2List.append(pts2)
        plt.close('all')
        
        frameResults['pt1List'] = pts1
        frameResults['pt2List'] = pts2
        frameResults['frameName'] = frameName
        frameResults['translation'] = regInc.resultRig['translation'] 
        
        frameResultsMat = {'pt1List': pts1 , 'pt2List': pts2, 'frameName': frameName, 'im1': img1, 'im2': im2}
        # if len(pts2)>10:
        #     file = open(pathSave +   '/'+ str(indCount) + '_shiftResuly_' +  frameName + '.p', 'wb')
        #     data = {'frameResults': frameResults, 'pt2List': pt2List, 'frameName': frameName, 'translation': regInc.resultRig['translation']}        
        #     savemat(pathSave +   '/MatData_good/'+ str(indCount) + '_shiftResuly_' +  frameName[0:-4] +  ".mat", frameResultsMat)
        #     pickle.dump(data, file)
        #     file.close()  

print('exit')
exit()    
        