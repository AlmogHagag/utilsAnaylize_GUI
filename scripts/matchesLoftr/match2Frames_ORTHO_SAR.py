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

# framePath = root + '/minute_5_sec_29_step_1/'
# framePath = root + '/minute_7_sec_24_step_1/'
# framePath = root + '/minute_7_sec_47_step_1/'
# framePath = root + '/minute_8_sec_9_step_1/'
# framePath = root + '/minute_8_sec_32_step_1/'
# framePath = root + '/minute_9_sec_2_step_1_ayalize/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/1/'   # good
framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/10/'  # good
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/50/'  # good
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/150/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/230/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/400/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/440/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/470/'
# framePath = 'C:/Users/850503/Documents/Almog/data/nav/save/SAR/IMAGES/20/'

'''--------------------------------------------------------------------------'''
pathFrames = framePath 
if not os.path.exists(framePath + '/saveMatches/'):
    os.mkdir(framePath + '/saveMatches/')
if not os.path.exists(framePath + '/ptResults/'):
    os.mkdir(framePath + '/ptResults/')

    
print(os.path.dirname(os.path.abspath(__file__)))
pathSave =  framePath + '/saveMatches/'    
DebugFlag = 1
videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f[-3:]=='png' and (f[0:2]=='op' or f[0:3]=='sar')]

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
pt1List = []
pt2List = []
file_path = framePath + '/params.txt'

for angle in range(-4,4):   # = -6
    
    rescale = range(1,3)
    
    if not pt2List:
        im2 = cv2.imread(pathFrames + videoFrames[1])
        imSize = np.array([im2.shape[0]/2, im2.shape[1]/2], np.int32)[0]
        
        im1Original = cv2.imread(pathFrames + videoFrames[0])
        figMap, ax = plt.subplots(1, 2, num=98)
        ax[0].imshow(cv2.cvtColor(im1Original, cv2.COLOR_BGR2RGB))
        ax[0].set_title('imNav')
        ax[1].imshow(cv2.cvtColor(im2, cv2.COLOR_BGR2RGB))
        ax[1].set_title('SAR')
        plt.show()

        if not os.path.exists(file_path):
            pickedPixel = pick_pixel_by_click(np.copy(im1Original))
            file = open(file_path, 'w')
            text_to_write = str(pickedPixel['x']) + '\n' + str(pickedPixel['y'])
            file.write(text_to_write)
            file.close()
        else:
            with open(file_path, 'r') as file:
                x = int(file.readline()[0:-1])
                y = int(file.readline())
            pickedPixel = {'value': None, 'x': x, 'y': y}


        im1 = im1Original[pickedPixel['x']-imSize:pickedPixel['x']+imSize, pickedPixel['y']-imSize:pickedPixel['y']+imSize]

    regInc = registration([], [], [im1.shape[0],im1.shape[1]],matchesAlgo,pathSave,DebugFlag)
    regInc.rootSave = pathSave
    '''--------------------------------------------------------------------------'''
    camera_matrix = np.array([   [2*im1.shape[1]/2, 0, im1.shape[1]/2]   , [0, 2*im1.shape[1]/2, im1.shape[0]/2], [0.0, 0.0, 1]])
    pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, im2, [], -angle, 1, rescale)
    regInc.DebugFlag = 1
    regInc.CorrespondenceDebug(im1, im2, pts1, pts2, numFig=angle, title1='', title2='', saveFig=True)
    pt1List.append(pts1)
    pt2List.append(pts2)
    plt.close('all')
    
pt1List = np.array([pt for lPt in pt1List for pt in lPt], np.float32)
pt1ListFullScale = np.zeros((pt1List.shape[0], pt1List.shape[1]))
pt1ListFullScale[:,0] = pt1List[:,0] +  pickedPixel['y'] - imSize
pt1ListFullScale[:,1] = pt1List[:,1] +  pickedPixel['x'] - imSize
pt2List = np.array([pt for lPt in pt2List for pt in lPt], np.float32)

data = {'pt1List': pt1List, 'pt2List': pt2List, 'pt1ListFullScale':pt1ListFullScale}
file = open(framePath + '/ptResults/' + 'ptCorrspondence.p', 'wb')
pickle.dump(data, file)
file.close()  


#----------------------------------------------------------------------------------------------
#---------------find translation using hist on both of the axis--------------------------------
#----------------------------------------------------------------------------------------------

fig4, ax4 = plt.subplots(1,2, num=40)
ax4[0].imshow(im1)
ax4[1].imshow(im1Original)
ax4[0].plot(pt1List[:,0], pt1List[:,1], 'b.')
ax4[1].plot(pt1ListFullScale[:,0], pt1ListFullScale[:,1], 'b.')


fig41, ax41 = plt.subplots(1,1, num=41)
ax41.imshow(im2)
ax41.plot(pt2List[:,0], pt2List[:,1], 'b.')

fig1, ax1 = plt.subplots(1,1, num=1)
ax1.hist(pt1ListFullScale[:,0]-pt2List[:,0], bins=100)
ax1.set_title('hist x')
fig1.savefig(framePath + 'histx.png', dpi=400)

fig2, ax2 = plt.subplots(1,1, num=2)
ax2.hist(pt1ListFullScale[:,1]-pt2List[:,1], bins=100)
ax2.set_title('hist y')
fig2.savefig(framePath + 'histY.png', dpi=400)


countX, axisHistX = np.histogram(pt1ListFullScale[:,0]-pt2List[:,0], bins=100)
countY, axisHistY = np.histogram(pt1ListFullScale[:,1]-pt2List[:,1], bins=100)

from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sigma = 1
filtered_data = gaussian_filter1d(countY, sigma)
peaks, _ = find_peaks(filtered_data, height=15)  # You can customize height and other parameters
fig5, ax5 = plt.subplots(1,1, num=25)
ax5.plot(axisHistY[1:], filtered_data)
ax5.set_title('Filter Y')
peakY = axisHistY[np.argmax(filtered_data)+1]

sigma = 1
filtered_data = gaussian_filter1d(countX, sigma)
peaks, _ = find_peaks(filtered_data, height=15)  # You can customize height and other parameters
fig5, ax5 = plt.subplots(1,1, num=35)
ax5.plot(axisHistX[1:], filtered_data)
ax5.set_title('Filter  X')
peakX = axisHistX[np.argmax(filtered_data)+1]

labelShifts =  framePath +  'labelShifts.txt'
with open(labelShifts, 'r') as file:
    x = int(file.readline()[0:-1])
    y = int(file.readline())
                
peaks = [peakX, peakY]
error = [peakX-x, peakY-y]

saveResult =  framePath +  '/saveResult.txt'

file = open(saveResult, 'w')
text_to_write = str(peaks[0]) + ',' + str(peaks[1]) + '\n' +str(error[0]) + ',' + str(error[1])
file.write(text_to_write)
file.close()
            
#------------------------------------------------------------------------
#------------------------------------------------------------------------


fig1, ax1 = plt.subplots(1,1, num=1)
ax1.hist(pt1List[:,0]-pt2List[:,0], bins=100)
fig1.savefig(framePath + 'histx.png', dpi=400)

fig2, ax2 = plt.subplots(1,1, num=2)
ax2.hist(pt1List[:,1]-pt2List[:,1], bins=100)
fig2.savefig(framePath + 'histY.png', dpi=400)

fig3, ax3 = plt.subplots(1,1, num=3)
ax3.scatter(pt1List[:,0]-pt2List[:,0], pt1List[:,1]-pt2List[:,1], s=10)
fig3.savefig(framePath + 'hist2d.png', dpi=400)




fig4, ax4 = plt.subplots(1,3, num=4)
ax4[0].imshow(im1)
ax4[1].imshow(im2)
im1Original = cv2.imread(pathFrames + videoFrames[0])

ax4[2].imshow(im1Original)

ax4[0].plot(im1.shape[0]/2, im1.shape[1]/2, 'b.')
ax4[1].plot(im1.shape[0]/2-axisHistX[countX.argmax()], im1.shape[1]/2-axisHistY[countY.argmax()], 'b.')
ax4[1].plot(im1.shape[0]/2-axisHistX[countX.argmax()], im1.shape[1]/2-axisHistY[peaks[0]], 'b.')
# ax4[0].plot(90,10, 'b.')

ax4[2].plot(pickedPixel['y']-imSize+im1.shape[0]/2, pickedPixel['x']-imSize+im1.shape[1]/2, 'b.')
fig4.savefig(framePath + 'finalMatch.png', dpi=400)

pt1Ortho = [pickedPixel['y']-imSize+im1.shape[0]/2,pickedPixel['x']-imSize+im1.shape[1]/2]
pt2Sar = [im1.shape[0]/2-axisHistX[countX.argmax()], im1.shape[1]/2-axisHistY[peaks[0]]]




