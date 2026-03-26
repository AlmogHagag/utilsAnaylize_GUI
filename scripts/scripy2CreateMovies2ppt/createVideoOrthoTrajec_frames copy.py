'''Run with micromamba testPy11, python 3.11.9, run with cuda'''
# Run this to create video of trajectory on ortho image, and frames running the nav video.
# to see trajectory from frames for this run, navScript.py
# You need to set the json to the relevant data set, and the debug folder if it not the defult one.
debug_ = 'Debug_frames_6400_9000_end_of_ortho'



import os
print(os.getcwd())
os.chdir("..")
print(os.getcwd())
import sys

# Main path
import pathlib
filePath = pathlib.Path(__file__).parent.resolve()


rootPath = 'C:/Users/Almog/Documents/code'
sys.path.append(rootPath + '/test2024/')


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

startImageInd = 100000000000   # 750, 200 # 200 # 1355 2460, 2710

# %%   videoFrames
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

rootSave = dataSetPath   +  setUpNav['rootSave']      # Save pathes
rootSaveResultsPickle =  dataSetPath + 'pickleResultsTrajec/'
pathSave = dataSetPath + '/results/' + str(datetime.now().day) + '.' + str(datetime.now().month) + '/'
rootDTM = (setUpNav['rootDTM'] if os.path.isabs(setUpNav['rootDTM']) else rootPath + setUpNav['rootDTM']) if os.path.exists(setUpNav['rootDTM']) else None

# %% mkdir
configNav(rootSave, dataSetPath)
debugPathHorn = dataSetPath + '/Debug/'

# %%   videoFrames

videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]
imNav = cv2.imread(framePath + videoFrames[10])
imNavSize = [imNav.shape[0], imNav.shape[1]]

NeterLocation = setUpNav["GEOlocation"]
if startImageInd>10**6:
    startImageInd = np.sort(np.array([int(debugFile[5:debugFile.find('.')]) for debugFile in os.listdir(debugPathHorn)]))[-2]

# %% '''-------------------------Calib------------------------------------'''
distCoeffs = np.zeros((4,1), np.float64) 
focalLength = [0.0, 0.0]
pixelSize =  setUpNav["pixelSize"]  # mm
sensorSize = [imNavSize[1]*pixelSize, imNavSize[0]*pixelSize] # [13.1875, 8.79168]
diagonalLensAngle = setUpNav["FOVangle"]
focalLengthMM = ((sensorSize[0]/2)**2+(sensorSize[1]/2)**2)**0.5/np.tan(diagonalLensAngle/2*np.pi/180)
cx = setUpNav['cx'] if 'cx' in list(setUpNav.keys())     else imNavSize[1]/2
cy = setUpNav['cy'] if 'cy' in list(setUpNav.keys()) else imNavSize[0]/2
focalLength[0] = setUpNav['fx'] if 'fx' in list(setUpNav.keys()) else focalLength[0]
focalLength[1] = setUpNav['fy'] if 'fy' in list(setUpNav.keys()) else focalLength[1]
focalLengthMM =  (focalLength[0] * pixelSize+ focalLength[1]* pixelSize)/2 

cameraParamsInc = cameraParams(focalLength, focalLengthMM, cx, cy, distCoeffs, sensorSize, diagonalLensAngle, setUpNav)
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

from datetime import datetime

debugFolder = 'debugFolder'
debugFolder = 'debug'

if runDebugMode:
    if not os.path.exists(dataSetPath + '/' + debugFolder + '/'):
        os.mkdir(dataSetPath + '/' + debugFolder + '/') 
    file = open(dataSetPath + '/' + debugFolder + '/debug' + str(startImageInd) + '.p', 'rb')
    # ctime = os.path.getctime(dataSetPath + '/Debug/debug' + str(startImageInd) + '.p')   # creation time (Unix: inode change time)
    mtime = os.path.getmtime(dataSetPath + '/' + debugFolder +'/debug' + str(startImageInd) + '.p')   # last modified time
    print(datetime.fromtimestamp(mtime).strftime('%d/%m/%y %H:%M'))
    date = datetime.fromtimestamp(mtime).strftime('%d/%m/%y %H:%M')

    data = pickle.load(file)
    nav.pnp_List = data['nav_pnp_List']
    PtsOrthoLast = data['PtsOrthoLast'] ; indFrame = data['indFrame']
    imNavLast = cv2.imread(framePath + data['frameName'])  # data['imNavLast']  frameName
    geoEstimation['ptOnGroundPixelCenter'] = data['ptOnGroundPixelCenter']; ptOnSourceNavIm = data['ptOnSourceNavIm']; 
    displacementOrtho = data['displacementOrtho']; slamUTMPos = data['slamUTMPos']; # integrationSlam = data['integrationSlam']; 
    temp = nav.localMap.mapFinderVec; anchorStatus = data['anchorStatus']; # nav = data['nav']; 
    ptOnSourceNavImLast = data['ptOnSourceNavIm']  

    orthoLast = localMapInc.ortho[data['patchPos'][1]:  data['patchPos'][1]+ROIsizePixels[0], data['patchPos'][0]:data['patchPos'][0]+ROIsizePixels[1],:] # as been change to optimize memory
    localMapInc = nav.localMap
    localMapInc.mapFinderVec = temp 
    localMapInc.mapPatch = np.copy(orthoLast)  # as been change to optimize memory 
    file.close() 

    # Note: nav is not from the pickle file, but from the  main script, therfore need to run in debug and set the startImageInd
    navPosDataAnchorPNP_indFrame = np.array([pnpR['indFrame'] for pnpR in nav.pnp_List])  
    navPosDataAnchorPNP_Rot = np.array([pnpR['Rot'] for pnpR in nav.pnp_List])  
    navPosDataAnchorPNP = np.array([pnpR['pnpPos'] for pnpR in nav.pnp_List])  
    navPosDataAnchorPNP = np.array([pnpR['pnpPos'] for pnpR in nav.pnp_List])  

    pixelLocationList = navPosDataAnchorPNP
    file = open(dataSetPath + '/' + debugFolder + '/debug' + str(0) + '.p', 'rb')
    data = pickle.load(file)
    start0 = data['frameName'].split('.')[0]
    jump = navPosDataAnchorPNP_indFrame[1]-navPosDataAnchorPNP_indFrame[0]

    import shutil
    framesCopyPath = dataSetPath + '/frames_copy/'
    os.makedirs(framesCopyPath, exist_ok=True)
    for i, indFrame in enumerate(navPosDataAnchorPNP_indFrame):
        src = framePath + str(int(start0)+i*jump).zfill(6) + '.tif'
        dst = framesCopyPath + str(i).zfill(5)  + str(int(i)).zfill(5) + '.png'
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            print(f'missing: {src}')
    print(f'copied {len(navPosDataAnchorPNP_indFrame)} frames to {framesCopyPath}')


    import cv2
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    resizeIm = 5
    w, h = localMapInc.ortho.shape[1], localMapInc.ortho.shape[0]
    orthoResize = cv2.resize(localMapInc.ortho, (w // resizeIm, h // resizeIm), interpolation=cv2.INTER_AREA)
    os.makedirs(pathSave, exist_ok=True)
    for u in range(navPosDataAnchorPNP.shape[0]):
        frame = orthoResize.copy()
        for pt in navPosDataAnchorPNP[0:u]:
            cv2.circle(frame, (int(pt[0] // resizeIm), int(pt[1] // resizeIm)), 15, (0, 0, 255), -1)
        cv2.imwrite(pathSave + str(u).zfill(5) + '.png', frame)
        print(u)
        print(pathSave + str(u).zfill(5) + '.png')




