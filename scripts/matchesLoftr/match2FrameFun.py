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



def matchFrames(pathFrames, fileName, pathSave, navParams, regInc):
    
    print(os.path.dirname(os.path.abspath(__file__)))
    DebugFlag = 1
    imageType = ['png', 'jpg', 'jpeg']
    videoFrames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f)) and f.split('_')[0] == fileName and any(f.lower().endswith(ext) for ext in imageType)]

    '''--------------------------------------------------------------------------'''
    im1 = cv2.imread(pathFrames + videoFrames[0])
    im2 = cv2.imread(pathFrames + videoFrames[1])
    focalXY = [im2.shape[1], im2.shape[0] ]
    focalMM = [np.NaN, np.NaN ] 

    # configReg = {"loftr": False,  "AspanFormer": False, "RoMa": 1, "useHistory": False, 'loftrWeight': 'outdoor_ds.ckpt'}
    # cameraParamsInc = cameraParams(focalXY, focalMM, im1.shape[0]/2, im1.shape[1]/2, np.NaN, np.NaN, np.NaN)
    # regInc = registration(cameraParamsInc, [], 1, rootPath, pathSave, DebugFlag, configReg)

    regInc.rootSave = pathSave

    pt1List = []
    pt2List = []

    runTimeLofterExtractMatchs, pts1, pts2, inliers = regInc.lofterExtractMatchs(im1, im2, [], navParams, indFrame=1)
    regInc.CorrespondenceDebug(im1, im2, pts1, pts2, numFig='', title1= videoFrames[1], title2= videoFrames[0], saveFig=True, forcePlot=1)

    plt.close('all')
    
    return pts1, pts2, im1, im2
    
if __name__=='__main__':
    
    SourceFrames = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/2_main_CUT/'
    
    folderNames = [name for name in os.listdir(SourceFrames) if os.path.isdir(os.path.join(SourceFrames, name))] 

    DebugFlag = 1
    configReg = {"loftr": 1,  "AspanFormer": False, "RoMa": 0, "useHistory": False, 'loftrWeight': 'outdoor_ds.ckpt'}
        
    cameraParamsInc = cameraParams([np.NaN, np.NaN ], [np.NaN, np.NaN ], np.NaN, np.NaN, np.NaN, np.NaN, np.NaN)
    regInc = registration(cameraParamsInc, [], 1, rootPath, [], DebugFlag, configReg)
    
    navParams = {'angle': 0, 'rangeScale': range(1,5), 'FOV': 0 ,'saveParis': 0}
    
    
    folderName = '001674'
    [[i,name] for i,name in enumerate(folderNames) if name==folderName]
    folderNames_ = [name for i,name in enumerate(folderNames) if name==folderName]
    
    if folderNames_:
        folderNames = folderNames_
    
    for fileName in folderNames:
        
        pathFrames = SourceFrames + fileName + '/'

        match_folder = os.path.join(pathFrames, 'match')
        os.makedirs(match_folder, exist_ok=True)
        
        pathSave = match_folder +  '/'+ fileName + '_match.png'
        print(Fore.GREEN + f'Processing folder: {pathSave}' + Style.RESET_ALL)
        pts1, pts2, im1, im2 = matchFrames(pathFrames, fileName, pathSave, navParams, regInc)
        H, inliers = cv2.findHomography(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=100, maxIters=1000)
        
        im2_warped = cv2.warpPerspective(im2, H, (im1.shape[1], im1.shape[0]))
        # Overlay im1 and im2_warped side by side for comparison
        fig, axs = plt.subplots(1, 2, figsize=(16, 8))
        axs[0].set_title("Reference Image (im1)")
        axs[0].imshow(cv2.cvtColor(im1, cv2.COLOR_BGR2RGB))
        axs[0].axis('off')
        axs[1].set_title("Warped Image (im2_warped)")
        axs[1].imshow(cv2.cvtColor(im2_warped, cv2.COLOR_BGR2RGB))
        axs[1].axis('off')
        plt.tight_layout()
        plt.show()


        
        cv2.imwrite(os.path.join(match_folder, f"{fileName}_im2_warped.png"), im2_warped)
        print(Fore.GREEN + 'Done matching frames' + Style.RESET_ALL)
    
   