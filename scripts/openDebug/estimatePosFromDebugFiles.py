'''Run with micromamba testPy11, python 3.11.9, run with cuda'''
# match2Frames
# C:\Users\850503\Documents\Almog\navigation\navIAI\scripts\match2Frames.py
import os
print(os.getcwd())
os.chdir("..")
print(os.getcwd())
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import copy

import plotly.io as pio
pio.renderers.default = 'browser'
import plotly.graph_objects as go

# Main path
rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'
sys.path.append(rootPath + '/navIAI/')

sys.path.append(rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.append('C:/Users/oper/Documents/Nav/SatelliteMapTranslPix2Pix-GAN/python_for_microscopists-master/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/src/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/demo/')
        

from cvUtils.registration import registration

import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from mapUtils.TFWread import mapInfrastructure
from navUtils.navStructures import navigation, cameraParams
from os import listdir
from os.path import isfile, join
import pickle 
from colorama import Fore, Back, Style
import time
from cvUtils.integrationWithSLAM import SlamAnchor
from scripts.pnp.pnpAngaleAnalysis import estimate_pose_from_homography
from scripts.pnp.plotRotPos import plotCameraPlotly , plot_camera_and_plane
cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)
import pathlib
filePath = pathlib.Path(__file__).parent.resolve()
import json



''' init algo'''
runDebugMode = 1   # False, True
startImageInd = 0    # 750, 200 # 200 # 1355 2460, 2710
operateSlam = False  # True, False
DebugFlag = False
# if not DebugFlag and not runDebugMode:
    # matplotlib.use('Agg')

rootJson = './../../json/nav/lowFlights/nav_pro_cyber.json'

# Convert JSON String to Python
with open(filePath._str + rootJson) as json_file:
    setUpNav = json.load(json_file)

rootPath = setUpNav['rootPath'] 
rootPathCode = setUpNav['rootPathCode']  
dataSetPath = rootPath  +  setUpNav['dataSetPath'] 
framePath = dataSetPath  +  setUpNav["framePath"]     # Frame path
rootSave = dataSetPath   +  setUpNav['rootSave']      # Save pathes
orthoPath = rootPath  +  setUpNav['orthoPath']        # Orto, DTM Path 
startLocation = setUpNav["GEOlocation"]
rootDTM =  rootPath   +  setUpNav["rootDTM"]  
ROIsizePixels = setUpNav['ROIsizePixels']  

debugPathHorn = dataSetPath + '/Debug/'

# %%   videoFrames

videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]
imNav = cv2.imread(framePath + videoFrames[0])
imNavSize = [imNav.shape[0], imNav.shape[1]]

# %% '''-------------------------Calib------------------------------------'''
distCoeffs = np.zeros((4,1), np.float64) 
pixelSize =  setUpNav["pixelSize"]  # mm
sensorSize = [imNavSize[1]*pixelSize, imNavSize[0]*pixelSize] # [13.1875, 8.79168]
diagonalLensAngle = setUpNav["FOVangle"]
focalLengthMM = ((sensorSize[0]/2)**2+(sensorSize[1]/2)**2)**0.5/np.tan(diagonalLensAngle/2*np.pi/180)
focalLength = [focalLengthMM/ pixelSize, focalLengthMM/ pixelSize]
cameraParamsInc = cameraParams(focalLength, focalLengthMM, imNavSize[1]/2, imNavSize[0]/2, distCoeffs, sensorSize, diagonalLensAngle)
pointOnSensor = cameraParamsInc.PointOnSensor()
cameraParamsInc.K[0,0] = 580.1655055909255
cameraParamsInc.K[1,1] = 580.1663257583597
cameraParamsInc.K[0,2] = 325.5909861868206
cameraParamsInc.K[1,2] = 274.3577562264157 
# mu: 580.1655055909255; mv: 580.1663257583597
# u0: 325.5909861868206  v0: 274.3577562264157
'''-------------------------end Calib------------------------------------'''

# %% configure mapInfrastructure
'''----------------------------Map---------------------------------------'''
mapIntra = mapInfrastructure(orthoPath, framePath, rootDTM, setUpNav)  # init class
mapIntra.initInfrastructure()
localMapInc = mapIntra.returnTFWcloseTOaimLocation(startLocation, setUpNav['ROIsizePixels'])

if DebugFlag:
    fig, ax = plt.subplots(1,1, num=98)
    ax.imshow(cv2.cvtColor(localMapInc.ortho, cv2.COLOR_BGR2RGB))
    ax.set_title('ortho')
    
configReg = {"loftr": True,  "AspanFormer": False, "RoMa": 0, "useHistory": False, 'loftrWeight': 'outdoor_ds.ckpt'}
regInc = registration(cameraParamsInc, localMapInc, [imNav.shape[0],imNav.shape[1]], rootPathCode, rootSave, DebugFlag, configReg)
integrationSlam = SlamAnchor(setUpNav['operateSlam'], localMapInc, debugPathHorn)
GeoLocForSelectingOrtho = [0,0]
platformPixelLocation= [0,0]
nav = navigation(GeoLocForSelectingOrtho,1, platformPixelLocation, localMapInc, regInc, cameraParamsInc, integrationSlam, setUpNav)
mapIntra.setRegistrationInctance(regInc)
localMapInc.setRegistrationInctance(regInc)


debugFiles = os.listdir(dataSetPath + '/Debug/')
debugFiles = np.sort(np.array([int(debugFiles[i].split('debug')[1].split('.')[0]) for i in range(len(os.listdir(dataSetPath + '/Debug/'))) if 'debug' in debugFiles[i]]))
pnp_List = [];rotList_pnp = []
projectResult = []
vC = np.zeros((3,1), np.float32)
mRot = np.eye(3)

# debugFiles = debugFiles[0:]

for imageInd in debugFiles:    
    
    file = open(dataSetPath + '/Debug/debug' + str(imageInd) + '.p', 'rb'); data = pickle.load(file)   
    PtsOrthoLast = data['PtsOrthoLast'] ; indFrame = data['indFrame']; imNavLast = cv2.imread(framePath + data['frameName'])  # data['imNavLast']  frameName
    ptOnGroundPixelCenter = data['ptOnGroundPixelCenter']; ptOnSourceNavIm = data['ptOnSourceNavIm']; displacementOrtho = data['displacementOrtho']; 
    slamUTMPos = data['slamUTMPos']; temp = nav.localMap.mapFinderVec; anchorStatus = data['anchorStatus']; ptOnSourceNavImLast = data['ptOnSourceNavIm']; 
    orthoLast = localMapInc.ortho[data['patchPos'][1]:  data['patchPos'][1]+ROIsizePixels[0], data['patchPos'][0]:data['patchPos'][0]+ROIsizePixels[1],:] # as been change to optimize memory
    localMapInc = nav.localMap; localMapInc.mapFinderVec = temp 
    localMapInc.mapPatch = np.copy(orthoLast); regInc.localMapInc = localMapInc; file.close() 

    currentOrtho = localMapInc.ortho[data['patchPos'][1]:  data['patchPos'][1]+ROIsizePixels[0], data['patchPos'][0]:data['patchPos'][0]+ROIsizePixels[1],:]
    PtsOrthoFullOrtho = np.array([data['patchPos'][0] + PtsOrthoLast[:,0], data['patchPos'][1] + PtsOrthoLast[:,1]], np.float32).T
    
    if DebugFlag:
        fig, ax = plt.subplots(1,1, num=99)
        ax.imshow(localMapInc.ortho)
        ax.plot(PtsOrthoFullOrtho[:,0], PtsOrthoFullOrtho[:,1], 'ro', markersize=2)

        fig, ax = plt.subplots(1,1, num=88)
        ax.imshow(imNavLast)
        ax.plot(ptOnSourceNavIm[:,0], ptOnSourceNavIm[:,1], 'r.', markersize=2)
            
        fig, ax = plt.subplots(1,1, num=98)
        ax.imshow(localMapInc.mapPatch)
        ax.plot(PtsOrthoLast[:,0], PtsOrthoLast[:,1], 'ro', markersize=2)
        plt.show()

    # regInc.CorrespondenceDebug(imNavLast, localMapInc.mapPatch, ptOnSourceNavIm, PtsOrthoLast, numFig=indFrame,  title1='', title2='', saveFig=1, forcePlot=1)
    # plt.show()
    # %% Estimate position on ortho pixel coordinate
    ptOnSensorTestPNP_ = ptOnSourceNavIm.copy()
    # ptOnSensorTestPNP_[:, 1] = cameraParamsInc.K[1,2]*2 - ptOnSourceNavIm[:, 1]     
    # print('Note: running on pixel coordinate in 3d the sensor pixel in Y axis flip  ynew = imageSize(512) - y  coonfiguration change when 3d points are pixels in order to save right coordinate system ')
    
    PtsOrthoFullOrtho_ = np.zeros((PtsOrthoFullOrtho.shape[0],3))
    PtsOrthoFullOrtho_[:,0:2] = PtsOrthoFullOrtho 

    print('Must normlize opencv do not do that !!!!!!!!!!!!!!!!')
    mean_utm = np.mean(PtsOrthoFullOrtho_, axis=0)                       # 1. Compute mean (centroid) of the 3D points
    pt2_utm_centered = PtsOrthoFullOrtho_ - mean_utm                     # 2. Shift points to be centered at zero
    max_dist = np.max(np.linalg.norm(pt2_utm_centered, axis=1))     # 3. Find the maximum absolute distance from the centroid
    scale = 1.0 / max_dist                                          # 4. Scale points to fit within a reasonable range (e.g., [-1, 1])
    pt3_normalized = pt2_utm_centered * scale
    pt3_normalized = pt3_normalized.astype(np.float64)
    init_tvec = -mRot@(vC-mean_utm) * scale
    
    ptOnSensorNormlizePNP_ = (np.linalg.inv(cameraParamsInc.K)@np.hstack((ptOnSensorTestPNP_, np.ones((ptOnSensorTestPNP_.shape[0],1)))).T).T
    
    if imageInd==0:
        success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(objectPoints=pt3_normalized, imagePoints=ptOnSensorNormlizePNP_[:,0:2],
        cameraMatrix=np.eye(3), distCoeffs=np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=15.0,   # You can adjust this threshold
        confidence=0.99, iterationsCount=10000)
        # SOLVEPNP_ITERATIVE, SOLVEPNP_EPNP
    else:
        success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(objectPoints=pt3_normalized, imagePoints=ptOnSensorNormlizePNP_[:,0:2],
            cameraMatrix=np.eye(3), distCoeffs=np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=15.0,   # You can adjust this threshold
            confidence=0.99, iterationsCount=10000, rvec=init_rvec, tvec=init_tvec, useExtrinsicGuess=True)
    
    init_rvec = rotation_vector
    # init_tvec = translation_vector
    
    mRot = cv2.Rodrigues(np.asarray(rotation_vector,np.float64))[0]
    vC_normlize = -mRot.transpose()@translation_vector.squeeze()   
    vC = vC_normlize/scale + mean_utm
    
    H, _ = cv2.findHomography(PtsOrthoFullOrtho_[:, :2], ptOnSourceNavIm, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    R_homography, t_homography = estimate_pose_from_homography(H, cameraParamsInc.K)
    C = -R_homography.transpose()@t_homography  
    
    projectResult.append({'C': C, 'R': R_homography, 't': t_homography, 'H': H})
    pnp_List.append({'pnpPos': vC, 'Rot': mRot, 't': translation_vector, 'anchorStatus': anchorStatus})
    # print('pnp camera pos = ', vC)
    
    if DebugFlag:
        projected_pts, _ = cv2.projectPoints(PtsOrthoFullOrtho_, rotation_vector, translation_vector, cameraParamsInc.K, None)
        projError = projected_pts.squeeze(1) - ptOnSensorTestPNP_
        fig, ax = plt.subplots(1,1, num=5)
        ax.plot(projError[inliers,0], projError[inliers,1], 'ro', markersize=2)
        
        # rescale = 4
        ortho_resize = np.copy(localMapInc.ortho[0:4000,0:5000,:])
        # mapRe = cv2.resize(ortho_resize, (ortho_resize.shape[1]//rescale, ortho_resize.shape[0]//rescale))
        # gray_img = cv2.cvtColor(mapRe, cv2.COLOR_BGR2GRAY)
        plotCameraPlotly(vC, mRot, ortho_resize, PtsOrthoFullOrtho_, arrow_length=250)
        # plotCameraPlotly(C.squeeze(), rescale, R_homography, gray_img, PtsOrthoFullOrtho_, arrow_length=250)
        # plot_camera_and_plane(mRot, vC, plane_equation=(0, 0, 1, 0)) 

projRes_R = []
pnp_resPos = []
for pnp_res in pnp_List:
    pnp_resPos.append(pnp_res['pnpPos'])
    projRes_R.append(pnp_res['Rot'])

pnp_resPos = np.array(pnp_resPos, np.float32)

fig, ax = plt.subplots(1,1, num=15)
ax.imshow(localMapInc.ortho)
ax.plot(pnp_resPos[:,0], pnp_resPos[:,1], 'b.', markersize=2)
plt.show()


projRes_C = []
projRes_T = []
for projRes_ in projectResult:
    projRes_C.append(projRes_['C'])
    projRes_T.append(projRes_['t'])


projRes_C = np.array(projRes_C, np.float32)
pnp_resPos = np.array(pnp_resPos, np.float32)
projRes_T   = np.array(projRes_T, np.float32)

# fig, ax = plt.subplots(1,1, num=16)
# ax.imshow(localMapInc.ortho)
# ax.plot(projRes_T[0:250,0], projRes_T[0:250,1], 'r.', markersize=2)



fig, ax = plt.subplots(1,1, num=150)
ax.imshow(localMapInc.ortho)
ax.plot(projRes_C[:,0], projRes_C[:, 1], 'r.', markersize=2)
ax.plot(pnp_resPos[:,0], pnp_resPos[:,1], 'b.', markersize=2)
# ax.plot(pnp_resPos[0:250,1], pnp_resPos[0:250,0], 'm.', markersize=2)
plt.show()


fig, ax = plt.subplots(1,1, num=155)
ax.plot(projRes_C[:,2], 'b-o', markersize=2)




























