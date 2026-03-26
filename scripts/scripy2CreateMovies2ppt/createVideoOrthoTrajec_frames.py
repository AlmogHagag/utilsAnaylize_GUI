'''Run with micromamba testPy11, python 3.11.9, run with cuda'''
# Run this to create video of trajectory on ortho image, and frames running the nav video.
# to see trajectory from frames for this run, navScript.py
# You need to set the json to the relevant data set, and the debug folder if it not the defult one.
debug_ = 'Debug_frames_1800_5800_crash_on_open_landscape'



import os
print(os.getcwd())
os.chdir("..")
print(os.getcwd())
import sys

# Main path
import pathlib
filePath = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve().parent.parent))

from cvUtils.cameraPose import loadFirstLocation
from cvUtils.registration import registration
from cvUtils.integrationWithSLAM import SlamAnchor

import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from mapUtils.TFWread import mapInfrastructure
from navUtils.navStructures import navigation, cameraParams
from jsonList.code.selectJson import getJson
from os import listdir
from os.path import isfile, join
import pickle 
from colorama import Fore, Back, Style
import time
from datetime import datetime
cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

import json
from config.config import configNav

print('\n\n\n\n')
print("--------------------------------------------")
print(f"Python executable: {sys.executable}")
print(f"Environment base directory: {sys.prefix}")
print("Environment variables:")
for key, value in os.environ.items():
    print(f"{key}: {value}")
print("--------------------------------------------")
print('\n\n\n\n')


''' init algo'''
runDebugMode = True   # False, True
startImageInd = 4400   # 750, 200 # 200 # 1355 2460, 2710
operateSlam = False  # True, False
DebugFlag = False

# if not DebugFlag and not runDebugMode:
    # matplotlib.use('Agg')
setUpNav = getJson(filePath)       
anchorStatus = setUpNav['anchorStatus']

ROIsizePixels = [key_ for key_ in list(setUpNav.keys()) if key_=='ROIsizePixels']
ROIsizePixels = setUpNav['ROIsizePixels']

# Main path
# rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = setUpNav['rootPath'] 
rootPathCode = setUpNav['rootPathCode']  
dataSetPath = rootPath  +  setUpNav['dataSetPath'] 
framePath = dataSetPath  +  setUpNav["framePath"]     # Frame path
slamDataPath = dataSetPath + setUpNav['slamDataPath'] # SLAM path
orthoPath = rootPath  +  setUpNav['orthoPath']        # Orto, DTM Path 
rootDTM =  rootPath   +  setUpNav["rootDTM"] 
rootDTM = [] 
rootSave = dataSetPath   +  setUpNav['rootSave']      # Save pathes
rootSaveResultsPickle =  dataSetPath + 'pickleResultsTrajec/'
pathSave = dataSetPath + '/results/' + str(datetime.now().day) + '.' + str(datetime.now().month) + '/'

# %% mkdir
configNav(rootSave, dataSetPath)
debugPathHorn = dataSetPath + '/Debug/'

# %%   videoFrames

videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]
imNav = cv2.imread(framePath + videoFrames[0])
imNavSize = [imNav.shape[0], imNav.shape[1]]

NeterLocation = setUpNav["GEOlocation"]
angle = 125

# %% '''-------------------------Calib------------------------------------'''
distCoeffs = np.zeros((4,1), np.float64) 
focalLength = [3651, 3651]
pixelSize =  setUpNav["pixelSize"]  # mm
sensorSize = [imNavSize[1]*pixelSize, imNavSize[0]*pixelSize] # [13.1875, 8.79168]
diagonalLensAngle = setUpNav["FOVangle"]
focalLengthMM = ((sensorSize[0]/2)**2+(sensorSize[1]/2)**2)**0.5/np.tan(diagonalLensAngle/2*np.pi/180)
cx = setUpNav['cx'] if 'cx' in list(setUpNav.keys())     else imNavSize[1]/2
cy = setUpNav['cy'] if 'cy' in list(setUpNav.keys()) else imNavSize[0]/2
focalLength[0] = setUpNav['fx'] if 'fx' in list(setUpNav.keys()) else focalLength[0]
focalLength[1] = setUpNav['fy'] if 'fy' in list(setUpNav.keys()) else focalLength[1]
focalLengthMM =  (focalLength[0] * pixelSize+ focalLength[1]* pixelSize)/2 

cameraParamsInc = cameraParams(focalLength, focalLengthMM, cx, cy, distCoeffs, sensorSize, diagonalLensAngle)
pointOnSensor = cameraParamsInc.PointOnSensor()
'''-------------------------End Calib------------------------------------'''
# %% configure mapInfrastructure
'''----------------------------Map---------------------------------------'''
mapIntra = mapInfrastructure(orthoPath, framePath, rootDTM, setUpNav)  # init class
mapIntra.initInfrastructure()
localMapInc = mapIntra.returnTFWcloseTOaimLocation(NeterLocation, setUpNav['ROIsizePixels'])

if DebugFlag:
    fig, ax = plt.subplots(1,1, num=98)
    ax.imshow(cv2.cvtColor(localMapInc.ortho, cv2.COLOR_BGR2RGB))
    ax.set_title('ortho')
    ax.plot(setUpNav['platformLocation'][1], setUpNav['platformLocation'][0],'.')
    
GeoLocForSelectingOrtho, platformPixelLocation, navParams = loadFirstLocation(dataSetPath, localMapInc, setUpNav)
navParams['angle'] = setUpNav['angle']
orthoLocationGeoUTM = localMapInc.Geo2utm(GeoLocForSelectingOrtho[0], GeoLocForSelectingOrtho[1])
# %% configure registration, SlamAnchor, navigation, mapInfrastructure
platformGEO = localMapInc.pixel2orthoCoordinates(platformPixelLocation)

# regInc = registration(cameraParamsInc, localMapInc, [imNav.shape[0],imNav.shape[1]], rootPathCode, rootSave, DebugFlag, setUpNav['configReg'])
# mapIntra.registrationOrtho() if we have number of google maps
integrationSlam = SlamAnchor(setUpNav['operateSlam'], localMapInc, debugPathHorn)
nav = navigation(GeoLocForSelectingOrtho,1, platformPixelLocation, localMapInc, [], cameraParamsInc, integrationSlam, setUpNav)
# mapIntra.setRegistrationInctance(regInc)
# localMapInc.setRegistrationInctance(regInc)

# %%  integrationSlam 
'''------------------------------- SLAM -------------------------------------------'''
if setUpNav['operateSlam']:
    slamData, posMap = integrationSlam.uploadDataFromFiles(slamDataPath, dataSetPath)
else:
    slamData = []
    posMap = []
    
if nav.integrationSlam.operateSlam:
    slamKeyMap = np.array([int(frameName) for frameName in list(posMap.keys())])
else:
    slamKeyMap = []
'''--------------------------------------------------------------------------'''
# %% Load date for debug mode.
imNavLast = []
ptOnSourceNavImLast = []
displacementOrtho = [0, 0]
PtsOrthoLast = []
orthoLast = []
geoEstimation = {'platPos': np.nan, 'mRot': np.nan, 'ptOnGroundPixelCenter' : nav.roundPixel, 'cornersOnGround': np.nan}
setUpNav['anchorStep'] = 10
anchorStep = setUpNav['anchorStep']




navPosFiles = [f for f in listdir(rootSaveResultsPickle) if isfile(join(rootSaveResultsPickle, f))  and f[0:6]=='navPos']
navPosFilesData = [os.path.getmtime(rootSaveResultsPickle + f) for f in listdir(rootSaveResultsPickle) if isfile(join(rootSaveResultsPickle, f))  and f[0:6]=='navPos']
if nav.methodPosEst == 'Projection':

    pixelLocationList = []
    frameFileName = []
    num = np.sort(np.array([f[5:-2] for f in os.listdir(dataSetPath + '/' + debug_ + '/')], np.int32))
    for n in range(num.__len__()-1):
        file = open(dataSetPath + '/' + debug_ + '/' + 'debug' + str(num[n]) + '.p', 'rb')
        dataFrame = pickle.load(file)
        file.close()
        pixelLocationList.append(dataFrame['navLocPixel'])
        frameFileName.append(dataFrame['frameName'])
    pixelLocationList = np.array(pixelLocationList)
else:
    ind = np.array(navPosFilesData).argmax()
    print('File create time ', time.ctime(navPosFilesData[ind]))

    file = open(rootSaveResultsPickle + '/' + navPosFiles[ind], 'rb')
    navPosData  = pickle.load(file)
    file.close() 

file = open(rootSaveResultsPickle + '/ortho.p', 'rb')
ortho_  = pickle.load(file)
file.close()  
if nav.methodPosEst != 'Projection':
    navPosDataSlam = np.array(navPosData['lLocPixelOrtoSLAM'])
    navPosDataAnchor = np.array(navPosData['lLocPixelOrto'])
    # note nav is not from the pickle file, but from the  main script, therfore need to run in debug and set the startImageInd
    navPosDataAnchorPNP = np.array([pnpR['pnpPos'] for pnpR in nav.pnp_List])  
    navPosDataAnchorPNPCorners = np.array([pnpR['conerPtOnGround'] for pnpR in nav.pnp_List]).reshape(-1, 3)

    worldPosEst = [localMapInc.pixel2orthoCoordinates(navPosDataAnchor[ii,:])  for ii in range(navPosDataAnchor.shape[0])]
    utmPosEst = worldPosEst if worldPosEst[0][0]>100 else [localMapInc.geo2utm(posGeo_) for posGeo_ in worldPosEst]
    geoPosEst = worldPosEst if worldPosEst[0][0]<100 else np.array([localMapInc.utm2geo(utmPos_) for utmPos_ in utmPosEst], np.float32)

    cropMin = navPosDataAnchor[:,0:2].min(axis=0).astype(np.int32) - np.array([600,600])
    cropLarge = navPosDataAnchor[:,0:2].max(axis=0).astype(np.int32) + np.array([400,400])

    fig, ax = plt.subplots(1,1, num=91) # display trajectory on ortho, using projection.
    ax.imshow(cv2.cvtColor(ortho_['ortho'],cv2.COLOR_BGR2RGB))
    lLocationUTMProjection = np.array(nav.lLocationUTM, np.float32)  # position using projection on ortho.
    ax.plot(lLocationUTMProjection[:,1], lLocationUTMProjection[:,0],'r.')

    # PNP result drow projection
    fig, ax = plt.subplots(1,1, num=98)
    ax.imshow(cv2.cvtColor(ortho_['ortho'],cv2.COLOR_BGR2RGB))
    # ax.plot(navPosDataAnchor[:,1], navPosDataAnchor[:,0], 'm.')
    ax.plot(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1],'r.')
else:

    cropMin = pixelLocationList.min(axis=0).astype(np.int32) - np.array([600,600])
    cropLarge = pixelLocationList.max(axis=0).astype(np.int32) + np.array([400,400])
    orthoCut = ortho_['ortho'][cropMin[0]:cropLarge[0], cropMin[1]:cropLarge[1], :]
    # PROJECTION result drow projection
    fig, ax = plt.subplots(1,1, num=98)
    ax.imshow(cv2.cvtColor(orthoCut,cv2.COLOR_BGR2RGB))
    # ax.plot(navPosDataAnchor[:,1], navPosDataAnchor[:,0], 'm.')
    ax.plot(pixelLocationList[:,1]-cropMin[1], pixelLocationList[:,0]-cropMin[0],'r.')


# create movie
videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]
frameFileName[0]

startFrameInd =[i for i,frameName in enumerate(videoFrames) if frameFileName[0]== frameName][0]
pathSave = dataSetPath + '/results/pptVideo/'
os.makedirs(pathSave, exist_ok=True)

# Pre-convert ortho image once (reused in every frame)
orthoCutRGB = cv2.cvtColor(orthoCut, cv2.COLOR_BGR2RGB)

# Create figure once, reuse it
# Adjust width ratios based on image sizes to maintain resolution
ortho_width = orthoCutRGB.shape[1]
nav_width = imNav.shape[1] // 2
width_ratio = ortho_width / nav_width
fig, ax = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={'width_ratios': [1.8, 1]})

count = 0
for frameName in videoFrames[startFrameInd:]:
    imNav = cv2.imread(framePath + frameName)
    if frameName == frameFileName[count]:
        count += 1  
        ax[0].clear()
        ax[0].imshow(orthoCutRGB)
        ax[0].plot(pixelLocationList[0:count,1]-cropMin[1], pixelLocationList[0:count,0]-cropMin[0],'r.')
        ax[0].set_aspect('auto')  # Allow proper scaling
        ax[0].axis('off')  # Remove axis
    else:
        print(frameName, '  ', frameFileName[count])
    
    # Clear previous content
    ax[1].clear()
    
    # Redraw
    ax[1].imshow(cv2.cvtColor(cv2.resize(imNav, (imNav.shape[1]//2, imNav.shape[0]//2)), cv2.COLOR_BGR2RGB))
    ax[1].set_aspect('auto')  # Allow proper scaling
    ax[1].axis('off')  # Remove axis
    fig.savefig(pathSave + 'ppt_' + frameName[:-4] + '.png', dpi=150, bbox_inches='tight')  # Increased DPI for better quality
    
plt.close(fig)
    