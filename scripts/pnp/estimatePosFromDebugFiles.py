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
rootPath = 'C:/Users/Almog/Documents/code/test2024/'
sys.path.append(rootPath)
     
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
from mpl_toolkits.mplot3d import Axes3D
from cvUtils.cameraPose import loadFirstLocation, saveForDebug



''' init algo'''
runDebugMode = 1   # False, True
startImageInd = 0    # 750, 200 # 200 # 1355 2460, 2710
operateSlam = False  # True, False
DebugFlag = False
# if not DebugFlag and not runDebugMode:
    # matplotlib.use('Agg')

rootJson = './../../jsonList/nav/lowFlights/nav_pro_cyber.json'
rootJson = './../../../test2024/jsonList/nav/lowFlights/ofek_376_1.json'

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
rootDTM = (setUpNav['rootDTM'] if os.path.isabs(setUpNav['rootDTM']) else rootPath + setUpNav['rootDTM']) if os.path.exists(setUpNav['rootDTM']) else None
debugPathHorn = dataSetPath + '/Debug/'

# %%   videoFrames

videoFrames = [f for f in listdir(framePath) if isfile(join(framePath, f))]
imNav = cv2.imread(framePath + videoFrames[0])
imNavSize = [imNav.shape[0], imNav.shape[1]]

# %% '''-------------------------Calib------------------------------------'''
sensorSize = [imNavSize[1]*setUpNav["pixelSize"], imNavSize[0]*setUpNav["pixelSize"]] 
sCalib = {'focalLengthMM': 0, 'focalLength': [0,0], 'distCoeffs': np.zeros((4,1), np.float64), 'sensorSize': sensorSize, 
          'diagonalLensAngle': setUpNav["FOVangle"], 'cxx': imNavSize[1]/2, 'cyy': imNavSize[0]/2, 'imNavSize': imNavSize}

cameraParamsInc = cameraParams(sCalib, setUpNav)
pointOnSensor = cameraParamsInc.PointOnSensor()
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
GeoLocForSelectingOrtho, platformPixelLocation, navParams = loadFirstLocation(dataSetPath, localMapInc, setUpNav)
 
regInc = registration(cameraParamsInc, localMapInc, [imNav.shape[0],imNav.shape[1]], rootPathCode, rootSave, DebugFlag, setUpNav['configReg'])
integrationSlam = SlamAnchor(setUpNav['operateSlam'], localMapInc, debugPathHorn)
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
lastFramePos = -100
for imageInd in debugFiles:    
    print(Fore.GREEN + 'Processing debug file: ' + str(imageInd) + Style.RESET_ALL)
    file = open(dataSetPath + '/Debug/debug' + str(imageInd) + '.p', 'rb'); data = pickle.load(file)   
    PtsOrthoLast = data['PtsOrthoLast'] ; indFrame = data['indFrame']; imNavLast = cv2.imread(framePath + data['frameName'])  # data['imNavLast']  frameName
    ptOnGroundPixelCenter = data['ptOnGroundPixelCenter']; ptOnSourceNavIm = data['ptOnSourceNavIm']; displacementOrtho = data['displacementOrtho']; 
    slamUTMPos = data['slamUTMPos']; temp = nav.localMap.mapFinderVec; anchorStatus = data['anchorStatus']; ptOnSourceNavImLast = data['ptOnSourceNavIm']; 
    orthoLast = localMapInc.ortho[data['patchPos'][1]:  data['patchPos'][1]+ setUpNav['ROIsizePixels'][1], data['patchPos'][0]:data['patchPos'][0]+setUpNav['ROIsizePixels'][0],:] # as been change to optimize memory
    localMapInc = nav.localMap; localMapInc.mapFinderVec = temp 
    localMapInc.mapPatch = np.copy(orthoLast); regInc.localMapInc = localMapInc; file.close() 

    currentOrtho = localMapInc.ortho[data['patchPos'][1]:  data['patchPos'][1]+ setUpNav['ROIsizePixels'][1], data['patchPos'][0]:data['patchPos'][0]+setUpNav['ROIsizePixels'][0],:]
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
    
    PtsOrthoFullOrtho_ = np.zeros((PtsOrthoFullOrtho.shape[0],3))
    PtsOrthoFullOrtho_[:,0:2] = PtsOrthoFullOrtho 

    # print('Must normlize opencv do not do that !!!!!!!!!!!!!!!!')
    mean_utm = np.mean(PtsOrthoFullOrtho_, axis=0)                       # 1. Compute mean (centroid) of the 3D points
    pt2_utm_centered = PtsOrthoFullOrtho_ - mean_utm                     # 2. Shift points to be centered at zero
    max_dist = np.max(np.linalg.norm(pt2_utm_centered, axis=1))     # 3. Find the maximum absolute distance from the centroid
    scale = 1.0 / max_dist                                          # 4. Scale points to fit within a reasonable range (e.g., [-1, 1])
    pt3_normalized = pt2_utm_centered * scale
    pt3_normalized = pt3_normalized.astype(np.float64)
    init_tvec = -mRot@(vC-mean_utm) * scale
    

    if not cameraParamsInc.model == 'fisheye':
        ptOnSensorNormlizePNP_ = (np.linalg.inv(regInc.mKcam) @ np.hstack((ptOnSensorTestPNP_, np.ones((ptOnSensorTestPNP_.shape[0],1)))).T).T
        ptSensorPixelUndistorted = ptOnSensorTestPNP_  # no distortion correction for pinhole
    else:
        image_points_reshaped = ptOnSensorTestPNP_.reshape(-1, 1, 2).astype(np.float64)

        ptOnSensorNormlizePNP_ = cameraParamsInc.disFun(image_points_reshaped, cameraParamsInc.K,
                cameraParamsInc.distCoeffs,
                P=cameraParamsInc.K  # Pass K as P to get pixel coordinates (not normalized)
            )
        ptOnSensorNormlizePNP_ = ptOnSensorNormlizePNP_.reshape(-1, 2)  # Reshape back to (N, 2)
        ptSensorPixelUndistorted = ptOnSensorNormlizePNP_.reshape(-1, 2)  # Reshape back to (N, 2)

        ptOnSensorNormlizePNP_ = (np.linalg.inv(cameraParamsInc.K) @ np.hstack((ptOnSensorNormlizePNP_, np.ones((ptOnSensorNormlizePNP_.shape[0],1)))).T).T


    lastFramePos = pnp_List[-1]['indFrame']  if pnp_List else -100
            
    if not pnp_List or  (indFrame - lastFramePos)>50:
        success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(objectPoints=pt3_normalized, imagePoints=ptOnSensorNormlizePNP_[:,0:2],
        cameraMatrix=np.eye(3), distCoeffs=np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=7.0,   # You can adjust this threshold
        confidence=0.9999, iterationsCount=10000)
        # SOLVEPNP_ITERATIVE, SOLVEPNP_EPNP
    else:
        success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(objectPoints=pt3_normalized, imagePoints=ptOnSensorNormlizePNP_[:,0:2],
            cameraMatrix=np.eye(3), distCoeffs=np.zeros((4,1)), flags=cv2.SOLVEPNP_IPPE, reprojectionError=7.0,   # You can adjust this threshold
            confidence=0.9999, iterationsCount=10000, rvec=init_rvec, tvec=init_tvec, useExtrinsicGuess=True)
    # SOLVEPNP_IPPE SOLVEPNP_ITERATIVE
    init_rvec = rotation_vector
    
    mRot = cv2.Rodrigues(np.asarray(rotation_vector,np.float64))[0]
    vC_normlize = -mRot.transpose()@translation_vector.squeeze()   
    vC = vC_normlize/scale + mean_utm
    # --------------------------------------------------------------------------------------
    projected_pts, jacobian  = cv2.projectPoints(pt3_normalized, rotation_vector, translation_vector, regInc.mKcam, None)
    projected_pts = projected_pts.squeeze(1)
            
    jacobian_rt = np.asarray(jacobian[:, :6])  # shape (2M, 6) — rvec+tvec columns
    N = inliers.shape[0]
    inliers_idx = inliers.flatten()
    # Filter Jacobian rows to inliers only (each point contributes 2 rows: 2i and 2i+1)
    inliers_rows = np.concatenate([2*inliers_idx, 2*inliers_idx + 1])
    jacobian_rt_inliers = jacobian_rt[inliers_rows, :]  # shape (2N, 6)
    residuals = (ptSensorPixelUndistorted[inliers_idx, 0:2] - projected_pts[inliers_idx, :]).reshape(2*N)  # in pixels
    # Estimate pixel noise variance sigma^2
    dof = max(1, 2*N - 6)   # degrees of freedom
    sigma2 = (residuals @ residuals) / float(dof)
    Info = (jacobian_rt_inliers.T @ jacobian_rt_inliers) / sigma2  # Information = (1/sigma2) * J^T J

    # Regularize if Info is ill-conditioned
    # Use pseudo-inverse or add small damping
    try:
        Cov = np.linalg.inv(Info)
    except np.linalg.LinAlgError:
        # damp and invert
        lam = 1e-8 * np.trace(Info)  # tiny damping relative to trace
        Cov = np.linalg.inv(Info + lam * np.eye(6))
    C_cov = mRot.T @ Cov[3:6, 3:6] @ mRot   
    if not np.isnan(C_cov).any() :
        eigenvalues, eigenvectors = np.linalg.eig(C_cov)
    else:
        eigenvalues, eigenvectors = np.zeros(3)*1e6, np.eye(3)*1e6
    # --------------------------------------------------------------------------------------



    pnp_List.append({'pnpPos': vC, 'Rot': mRot, 't': translation_vector, 'anchorStatus': anchorStatus, 'indFrame': indFrame,
    'eigenvalues': eigenvalues, 'eigenvectors': eigenvectors, 'C_cov': C_cov,
    'frameName': data['frameName'], 'inliers': inliers, 'residuals': residuals, 'sigma2': sigma2})    

    # Position and rotation using Homography, assume plane sence. 
    H, _ = cv2.findHomography(PtsOrthoFullOrtho_[:, :2], ptOnSourceNavIm, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    R_homography, t_homography = estimate_pose_from_homography(H, cameraParamsInc.K)
    C = -R_homography.transpose()@t_homography  
    projectResult.append({'C': C, 'R': R_homography, 't': t_homography, 'H': H})
    # print('pnp camera pos = ', vC)
    
    if DebugFlag:
        res2d = residuals.reshape(N, 2)
        fig, ax = plt.subplots(1,1, num=5)
        ax.plot(res2d[:, 0], res2d[:, 1], 'ro', markersize=2)
        
        # rescale = 4
        ortho_resize = np.copy(localMapInc.ortho[0:4000,0:5000,:])

        plotCameraPlotly(vC, mRot, ortho_resize, PtsOrthoFullOrtho_, arrow_length=250)
        # plotCameraPlotly(C.squeeze(), rescale, R_homography, gray_img, PtsOrthoFullOrtho_, arrow_length=250)
        # plot_camera_and_plane(mRot, vC, plane_equation=(0, 0, 1, 0)) 

projRes_R = []
pnp_resPos = []
pnp_resPos_conv = []
pnp_resPos_ind = []

for pnp_res in pnp_List:
    pnp_resPos_conv.append(np.linalg.norm(pnp_res['eigenvalues']))
    pnp_resPos.append(pnp_res['pnpPos'])
    projRes_R.append(pnp_res['Rot'])
    pnp_resPos_ind.append(pnp_res['frameName'].split('.')[0])


navPosDataAnchorPNP_indFrame = np.array([pnpR['indFrame'] for pnpR in pnp_List])  


pnp_resPos = np.array(pnp_resPos, np.float32)
navPosDataAnchorPNP = pnp_resPos
pnp_resPos_conv = np.array(pnp_resPos_conv, np.float32)

_eig = np.array(pnp_resPos_conv, dtype=float)
_eig_norm = (_eig - _eig.min()) / ((_eig.max() - _eig.min()) + 1e-12)
_pt_sizes = 1 + 50 * _eig_norm
# ax.scatter(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1], color='r', label='optical', s=_pt_sizes)


# ---------------------------------------------------
    
#--------------------Analiyis-------------------
print('Finish run nav on frames from ', startImageInd, ' to ', videoFrames.__len__()-1)
print('Finish run nav on frames from ', startImageInd, ' to ', videoFrames.__len__()-1)
print('Finish run nav on frames from ', startImageInd, ' to ', videoFrames.__len__()-1)


# PNP result drow projection
fig, ax = plt.subplots(1,1, num=98)
ax.imshow(cv2.cvtColor(localMapInc.ortho,cv2.COLOR_BGR2RGB))
ax.scatter(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1], color='red', s=1/4)


if 'gps.csv' in os.listdir(setUpNav['rootPath']):

    gps_csv_path = setUpNav['rootPath'] + 'gps.csv'
    import pandas as pd
    gpsData = pd.read_csv(gps_csv_path)
    gpsGeo = gpsData[['latitude', 'longitude']].values
    gpsUTM = np.array([localMapInc.myProj(lon, lat) for lat, lon in gpsGeo])  # returns (easting, northing)
    gpsPixel = np.array([localMapInc.orthoCoordinatesGEO2pixel(np.array([utm[1], utm[0]])) for utm in gpsUTM])  # [northing, easting]
    ax.scatter(gpsPixel[:, 1], gpsPixel[:, 0], c='b', label='GPS', s= 1/4)
    ax.set_xlim(0, localMapInc.ortho.shape[1])
    ax.set_ylim(localMapInc.ortho.shape[0],0) 

    savefigurePath = setUpNav['rootPath'] + 'trajectory_comparison.png'
    
    plt.savefig(savefigurePath, dpi=300, bbox_inches='tight')
    print(f'Saved trajectory comparison figure to: {savefigurePath}')

    # ---- GPS comparison via frame_gps_synchronized.csv ----
    gps_csv_path = setUpNav['rootPath'] + 'frame_gps_synchronized.csv'
    if os.path.isfile(gps_csv_path):
        import pandas as pd
        gpsData_sync = pd.read_csv(gps_csv_path)    

    frame_nums = np.array(gpsData_sync['frame_name'].str.extract(r'(\d+)')[0].astype(int))
    
    indexs = [np.argmin(np.abs(int(videoFrames[pos][:-4]) - frame_nums)) for pos in navPosDataAnchorPNP_indFrame if pos<len(videoFrames)]
    gpsPixelList = []
    for ind in indexs:
        utm_x_val = float(gpsData_sync['utm_x'].iloc[ind])
        utm_y_val = float(gpsData_sync['utm_y'].iloc[ind])   # utm_y = northing

        # convert UTM -> ortho pixel  [row, col]
        gpsPixel = localMapInc.orthoCoordinatesGEO2pixel(np.array([utm_y_val, utm_x_val]))
        gpsPixelList.append(gpsPixel)
    gpsPixelList = np.fliplr(np.array(gpsPixelList))       # (N, 2) [row, col]
    # ax.plot(gpsPixelList[:, 0], gpsPixelList[:, 1], 'gx', label='GPS sync')
    # ax.scatter(gpsPixelList[:, 0], gpsPixelList[:, 1], c='g', label='GPS sync', s=1/4)
    ax.legend()

    meanError = np.mean(np.abs(gpsPixelList - navPosDataAnchorPNP[0:len(gpsPixelList), 0:2]), axis=0)*0.5
    plt.title('Trajectory  red=optNav  blue=GPS, mean error (m) = ' + str(meanError[0].round(2)))
    plt.savefig(savefigurePath, dpi=300, bbox_inches='tight')
    print(f'Saved trajectory comparison figure to: {savefigurePath}')



    meanError = np.mean(np.abs(gpsPixelList - navPosDataAnchorPNP[0:len(gpsPixelList), 0:2]), axis=0)*0.5
    plt.title('Trajectory  red=optNav  blue=GPS, mean error (m) = ' + str(meanError[0].round(2)))
    plt.savefig(savefigurePath, dpi=300, bbox_inches='tight')
    print(f'Saved trajectory comparison figure to: {savefigurePath}')

    meanError_ = 0.5*(gpsPixelList - navPosDataAnchorPNP[0:(gpsPixelList.shape[0]), 0:2])

    figError, axError = plt.subplots(1, 1, num=99)
    axError.plot(meanError_[:,0], meanError_[:,1], 'r.')
    sigmaX = np.std(meanError_[:,0])
    sigmaY = np.std(meanError_[:,1])
    axError.set_title('Error meter, sigmaX = ' + str(sigmaX.round(2)) + ' m, sigmaY = ' + str(sigmaY.round(2)) + ' m')
    axError.grid(True, alpha=0.3)
    
    # plt.savefig(savefigurePath, dpi=300, bbox_inches='tight')
    figError.savefig(savefigurePath.replace('.png', '_error.png'), dpi=300, bbox_inches='tight')
# --------------------------------------------








































































































# Smooth the 3D trajectory using a moving average filter
def moving_average(data, window_size=5):
    """Apply a simple moving average filter to a 2D array (Nx3)."""
    if window_size < 2:
        return data
    pad = window_size // 2
    padded = np.pad(data, ((pad, pad), (0, 0)), mode='edge')
    smoothed = np.zeros_like(data)
    for i in range(data.shape[0]):
        smoothed[i] = np.mean(padded[i:i+window_size], axis=0)
    return smoothed

smoothed_pnp_resPos = moving_average(pnp_resPos, window_size=7)



from smoothRotation.smoothRot import smooth_rotations_geodesic
# Smooth the rotations using Moving Geodesic Average
window_size = 5 # Must be odd
smoothedProjRes_R_geo = smooth_rotations_geodesic(projRes_R, window_size)


fig, ax = plt.subplots(1,1, num=15)
# ax.imshow(localMapInc.ortho)
ax.scatter(pnp_resPos[:,0], pnp_resPos[:,1], color='r', label='optical', s=_pt_sizes)
ax.set_title(rootJson[rootJson.find('lowFlights')+11:rootJson.find('.json')])

# ---- GPS Error Calculation using frame_gps_synchronized.csv ----
import pandas as pd
frame_gps_sync_path = os.path.join(dataSetPath, 'frame_gps_synchronized.csv')
if os.path.exists(frame_gps_sync_path):
    frame_gps_df = pd.read_csv(frame_gps_sync_path)

    # Auto-detect column names for frame index, latitude, longitude
    frame_col = next((c for c in frame_gps_df.columns if 'frame' in c.lower()), frame_gps_df.columns[0])
    lat_col   = next((c for c in frame_gps_df.columns if 'lat' in c.lower()), None)
    lon_col   = next((c for c in frame_gps_df.columns if 'lon' in c.lower()), None)
    # Ensure frame index column is integer for reliable lookup (handles "frame123" strings)
    frame_gps_df[frame_col] = frame_gps_df[frame_col].astype(str).str.replace('frame', '', regex=False).astype(int)
    frame_gps_lookup = frame_gps_df.set_index(frame_col)
    print(f'frame_gps_synchronized.csv: {len(frame_gps_lookup)} rows, columns={list(frame_gps_df.columns)}')
    print(f'  frame_col={frame_col}, lat_col={lat_col}, lon_col={lon_col}')
    print(f'  CSV frame range: [{frame_gps_lookup.index.min()}, {frame_gps_lookup.index.max()}]')
    print(f'  pnp_resPos_ind range: [{min(pnp_resPos_ind)}, {max(pnp_resPos_ind)}]')

    gps_pixel_sync = []
    pnp_valid_mask = []
    for i, frame_idx in enumerate(pnp_resPos_ind):
        frame_idx_int = int(frame_idx)
        if frame_idx_int in frame_gps_lookup.index:
            lat = frame_gps_lookup.loc[frame_idx_int, lat_col]
            lon = frame_gps_lookup.loc[frame_idx_int, lon_col]
            utm_e, utm_n = localMapInc.myProj(lon, lat)                            # easting, northing
            pix = localMapInc.orthoCoordinatesGEO2pixel(np.array([utm_n, utm_e]))  # returns (row, col)
            gps_pixel_sync.append(pix)
            pnp_valid_mask.append(True)
        else:
            gps_pixel_sync.append([np.nan, np.nan])
            pnp_valid_mask.append(False)

    gps_pixel_sync = np.array(gps_pixel_sync)   # shape (N,2): [:,0]=row, [:,1]=col
    pnp_valid_mask = np.array(pnp_valid_mask)
    print(f'Matched {pnp_valid_mask.sum()} / {len(pnp_valid_mask)} frames to GPS')

    if pnp_valid_mask.any():
        # pnp_resPos: [:,0]=x(col), [:,1]=y(row) | gps_pixel_sync: [:,0]=row, [:,1]=col
        err_col        = pnp_resPos[pnp_valid_mask, 0] - gps_pixel_sync[pnp_valid_mask, 1]
        err_row        = pnp_resPos[pnp_valid_mask, 1] - gps_pixel_sync[pnp_valid_mask, 0]
        err_dist_pixel = np.sqrt(err_col**2 + err_row**2)

        # Convert pixel error to metres using the ortho GSD
        gsd        = abs(getattr(localMapInc, 'dx', getattr(localMapInc, 'pixelSize', getattr(localMapInc, 'dxMeters', 1.0))))
        err_meters = err_dist_pixel * gsd

        valid_frames = [pnp_resPos_ind[j] for j, v in enumerate(pnp_valid_mask) if v]
        print(f'GPS-PNP error (pixels): mean={err_dist_pixel.mean():.2f}  std={err_dist_pixel.std():.2f}  max={err_dist_pixel.max():.2f}')
        print(f'GPS-PNP error (metres): mean={err_meters.mean():.2f}  std={err_meters.std():.2f}  max={err_meters.max():.2f}')

        # Overlay GPS sync positions on the ortho plot
        ax.scatter(gps_pixel_sync[pnp_valid_mask, 1], gps_pixel_sync[pnp_valid_mask, 0],
                   c='g', s=4, marker='x', label='GPS sync')

        # Draw lines between each PNP estimate and its matched GPS position
        from matplotlib.collections import LineCollection
        pnp_pts = np.stack([pnp_resPos[pnp_valid_mask, 0], pnp_resPos[pnp_valid_mask, 1]], axis=1)  # (N,2) col,row
        gps_pts = np.stack([gps_pixel_sync[pnp_valid_mask, 1], gps_pixel_sync[pnp_valid_mask, 0]], axis=1)  # (N,2) col,row
        segments = np.stack([pnp_pts, gps_pts], axis=1)  # (N, 2, 2)
        lc = LineCollection(segments, colors='yellow', linewidths=0.8, alpha=0.7, label='PNP-GPS error')
        ax.add_collection(lc)
        ax.legend()

        # Error vs frame index plot
        fig_err, ax_err = plt.subplots(1, 1, num=300)
        ax_err.plot(valid_frames, err_meters, 'r.-')
        ax_err.set_xlabel('Frame index')
        ax_err.set_ylabel('Error [m]')
        ax_err.set_title('PNP vs GPS position error')
        ax_err.grid(True)
    else:
        print('WARNING: No PNP frame indices matched the GPS CSV. Check that frame indices align.')
else:
    print(f'frame_gps_synchronized.csv not found in {dataSetPath}')


if 'gps.csv' in os.listdir(setUpNav['rootPath']):

    gps_csv_path = setUpNav['rootPath'] + 'gps.csv'
    import pandas as pd
    gpsData = pd.read_csv(gps_csv_path)
    gpsGeo = gpsData[['latitude', 'longitude']].values
    gpsUTM = np.array([localMapInc.myProj(lon, lat) for lat, lon in gpsGeo])  # returns (easting, northing)
    gpsPixel = np.array([localMapInc.orthoCoordinatesGEO2pixel(np.array([utm[1], utm[0]])) for utm in gpsUTM])  # [northing, easting]
    ax.scatter(gpsPixel[:, 1], gpsPixel[:, 0], c='b', label='GPS', s= 1/4)
    ax.set_xlim(0, localMapInc.ortho.shape[1])
    ax.set_ylim(localMapInc.ortho.shape[0],0) 
plt.show()





fig, ax = plt.subplots(1,1, num=152)
ax.plot(pnp_resPos[:,2],'bx-', markersize=2)
plt.show()





fig = plt.figure(num=200)
ax = fig.add_subplot(111, projection='3d')
ax.plot(pnp_resPos[:,0], pnp_resPos[:,1], pnp_resPos[:,2], 'b.-', markersize=2)
for i, pos in enumerate(pnp_resPos):
    if i % 10 == 0:  # Label every 10th point to avoid clutter
        ax.text(pos[0], pos[1], pos[2], str(i), color='red', fontsize=8)    
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Trajectory of pnp_resPos')
plt.show()


fig = plt.figure(num=205)
ax = fig.add_subplot(111, projection='3d')
# Plot camera axes for each camera position and rotation
axis_length = 15  # Length of the axes to plot

for i in range(pnp_resPos.shape[0]):
    pos = pnp_resPos[i,:]
    R = projRes_R[i]
    # Camera axes: columns of R
    x_axis = R[0, :] * axis_length
    y_axis = R[1, :] * axis_length
    z_axis = R[2, :] * axis_length*20

    # Plot X (red), Y (green), Z (blue) axes
    ax.quiver(pos[0], pos[1], pos[2], x_axis[0], x_axis[1], x_axis[2], color='r')
    ax.quiver(pos[0], pos[1], pos[2], y_axis[0], y_axis[1], y_axis[2], color='g')
    ax.quiver(pos[0], pos[1], pos[2], z_axis[0], z_axis[1], z_axis[2], color='b')
# Plot the plane z=0
# ax.set_xlim(2000, 3500)
# ax.set_ylim(2000, 3500)
# ax.set_zlim(-500, 100)
xlim = ax.get_xlim()
ylim = ax.get_ylim()
xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 20), np.linspace(ylim[0], ylim[1], 20))
zz = np.zeros_like(xx)
ax.plot_surface(xx, yy, zz, color='gray', alpha=0.3)


def CalculateGroundIntersection(pnp_resPos, projRes_R):
    # Calculate ground intersection points for each camera pose
    ground_hits = []
    for i in range(pnp_resPos.shape[0]):
        pos = pnp_resPos[i, :]
        R = projRes_R[i]
        z_axis = R[2, :]  # Camera's Z axis direction
        # Avoid division by zero if z_axis[2] is 0
        if np.abs(z_axis[2]) < 1e-8:
            ground_hits.append([np.nan, np.nan])
            continue
        lamda = -pos[2] / z_axis[2]
        hit_point = pos + lamda * z_axis
        ground_hits.append([hit_point[0], hit_point[1]])

    ground_hits = np.array(ground_hits)
    return ground_hits



ground_hits = CalculateGroundIntersection(pnp_resPos, projRes_R)
fig, ax = plt.subplots(1,1, num=206)
ax.plot(ground_hits[:,0], ground_hits[:,1], 'ko-', markersize=3)
ax.set_xlabel('X')
ax.set_ylabel('Y')
range_str = str(ground_hits.max(axis=0) - ground_hits.min(axis=0))
ax.set_title(f'ground hit, range: {range_str}')
plt.show()

groundHitsSmooth = CalculateGroundIntersection(smoothed_pnp_resPos, smoothedProjRes_R_geo)
fig, ax = plt.subplots(1,1, num=207)
ax.plot(groundHitsSmooth[:,0], groundHitsSmooth[:,1], 'ko-', markersize=3)
ax.set_xlabel('X')
ax.set_ylabel('Y')
range_str = str(groundHitsSmooth.max(axis=0) - groundHitsSmooth.min(axis=0))
ax.set_title(f'ground hit smooth rotation, range: {range_str}')
plt.show()




fig = plt.figure(num=201)
ax = fig.add_subplot(111, projection='3d')
# Plot the smoothed trajectory
ax.plot(smoothed_pnp_resPos[:,0], smoothed_pnp_resPos[:,1], smoothed_pnp_resPos[:,2], 'm-', linewidth=2, label='Smoothed')
ax.set_xlim(0, 3500)
ax.set_ylim(0, 3500)
ax.set_zlim(-500, 100)
# Plot the plane z=0
xlim = ax.get_xlim()
ylim = ax.get_ylim()
xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 20), np.linspace(ylim[0], ylim[1], 20))
zz = np.zeros_like(xx)
ax.plot_surface(xx, yy, zz, color='gray', alpha=0.3)

ax.legend()
    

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




























