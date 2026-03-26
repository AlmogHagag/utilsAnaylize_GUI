'''Run with micromamba testPy11, python 3.11.9, run with cuda,
The code create frames from ortho photo, the frames are created by simulating the motion of the camera and the blur of the sensor.
frames are created useing interpolation of the ortho photo, for that we use the grid_sample function from pytorch.
The grid (X,Y,0) is created by calculating ray from the camera to the ortho photo, the ray is calculated by using the camera parameters and the position of the camera.

the grid is created by the function grid_sample, the function create a grid of points in the ortho photo and then interpolate the values of the ortho photo at those points.
The code uses the cv2 library to read and write images, and the numpy library to perform mathematical operations. The code also uses the matplotlib library to plot the results.'''

import os
print(os.getcwd())
os.chdir("..")
print(os.getcwd())
import sys
import torch

# Main path
rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'

sys.path.append(rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.append(rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/src/')
sys.path.append(rootPath + '/deepMatchers/ml-aspanformer/demo/')
sys.path.append(rootPath + 'navIAI')    

from cvUtils.registration import registration
import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D
import copy
from scipy.linalg import expm
from mapUtils.TFWread import mapInfrastructure
from navUtils.navStructures import navigation, cameraParams
from os import listdir
from os.path import isfile, join
from colorama import Fore, Back, Style
from skimage.measure import ransac
import time
from datetime import datetime
import pathlib
import json
sys.path.append(rootPath + 'navIAI/scripts/optics/')    
from blurMotionAndDistanceCombine   import simulate_sensor_capture, apply_motion_blur

filePath = pathlib.Path(__file__).parent.resolve()
cv2.setRNGSeed(0)
np.set_printoptions(precision=7, suppress=True)

for iii in range(10):
    print('need to fix create image from rotation and use meter metric not pixel')
print('\n\n\n\n')
print("--------------------------------------------")
#   1️⃣, 2️⃣ ,3️⃣, 4️⃣, 5️⃣
print(f"Python executable: {sys.executable}")
print(f"Environment base directory: {sys.prefix}")
print("Environment variables:")
for key, value in os.environ.items():
    print(f"{key}: {value}")
print("--------------------------------------------")
print('\n\n\n\n')

# 1️⃣, 2️⃣ ,3️⃣, 4️⃣, 5️⃣

''' init algo'''
runDebugMode = False   # False, True
DebugFlag = False
runPNPtest = False
# if not DebugFlag and not runDebugMode:
    # matplotlib.use('Agg')
  
# %% 1️⃣ load params 

rootJson = './jsonCreateDataOrtho/magixBox_createImages.json'  
rootJson = './jsonCreateDataOrtho/magixBox_createImages_Sin.json'
rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM.json'
rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005.json'
rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_4000H.json'
rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_3000H.json'
rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_3000H_vel200.json'
rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_2000H_vel200.json'

# rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_1500H.json'
# rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_2000H.json'
# rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_1000H.json'
# rootJson = './jsonCreateDataOrtho/Sin_path_utm_fackDTM_2005_500H.json'


with open(filePath._str + rootJson) as json_file:
    setUpNav = json.load(json_file) 
    
rootPath = setUpNav['rootPath']   
dataSetPath = rootPath  +  setUpNav['dataSetPath'] 
framePath = dataSetPath  +  setUpNav["framePath"]     # Frame path
orthoPath = rootPath  +  setUpNav['orthoPath']        # Orto, DTM Path 
rootDTM =  rootPath   +  setUpNav["rootDTM"]  
rootSave = setUpNav['rootSave']      # Save pathes
pathSave = rootSave + '/results/' + str(datetime.now().day) + '.' + str(datetime.now().month) + '/'
setUpNav['ROIsizePixels'] = 250
vel = setUpNav['platformVelocity']
angle = setUpNav['angle']
camera = setUpNav['camera']  # Fov, pixelSize
deltaT = setUpNav['deltaT']
sensorSizePixels = setUpNav['sensorSize']
exposureTime = setUpNav['exposureTime']

# assert angle != 0
if not os.path.exists(rootSave):
    os.mkdir(rootSave) 
    os.mkdir(rootSave + '/frames') 

# %% mkdir
# debugPathHorn = dataSetPath + '/Debug/'

# %%  2️⃣ ---------------Calib------------------------------------
imNavSize = np.array([sensorSizePixels[0], sensorSizePixels[1]], np.int32)
imNav = np.zeros((imNavSize[1], imNavSize[0], 3))
distCoeffs = np.zeros((4,1), np.float64) 

sensorSizeMM = np.array([imNavSize[0]*setUpNav['camera']['pixelSize']*10**-6 , imNavSize[1]*setUpNav['camera']['pixelSize']*10**-6], np.float64) # in meter [m]

diagSensorSizeMM = np.sum(sensorSizeMM**2)**0.5 
focalLengthMM = (diagSensorSizeMM/2) / np.tan(np.deg2rad(setUpNav['camera']['FOV']/2   ))  # [m]
focalLength = focalLengthMM/(setUpNav['camera']['pixelSize']*10**-6)  # in pixels [pixel]

diagonalAngle = np.arctan(np.sum(imNavSize**2)**0.5/focalLength) * 180/np.pi
cameraParamsInc = cameraParams([focalLength, focalLength], focalLengthMM, imNavSize[0]/2, imNavSize[1]/2, distCoeffs, sensorSizeMM, diagonalAngle)
pointOnSensor = cameraParamsInc.PointOnSensor()
'''-------------------------end Calib------------------------------------'''
# %% 3️⃣ configure mapInfrastructure
'''----------------------------Map---------------------------------------'''
mapIntra = mapInfrastructure(orthoPath, framePath, rootDTM, setUpNav)  # init class
mapIntra.initInfrastructure()
NeterLocation = [0, 0] # GeoLocForSelectingOrtho
localMapInc = mapIntra.returnTFWcloseTOaimLocation(NeterLocation, setUpNav['ROIsizePixels'])
startPos = setUpNav['firstPos']  # pos in ortho in pixels No Meter

if DebugFlag:
    fig, ax = plt.subplots(1,1, num=98)
    ax.imshow(cv2.cvtColor(localMapInc.ortho, cv2.COLOR_BGR2RGB))
    ax.set_title('ortho')
    ax.scatter(startPos[0], startPos[1],s=5, c='r')

localMapInc.ortho = cv2.cvtColor(localMapInc.ortho, cv2.COLOR_BGR2GRAY)
platformGEO = localMapInc.pixel2orthoCoordinates(np.array([startPos[0], startPos[1]], np.int32))
utm = localMapInc.Geo2utm(platformGEO[1], platformGEO[0])

# %%  Simulate filter blur from motion

imageBase = localMapInc.ortho[120:120+1000, 812:812+1000]
plt.figure(figsize=(12, 4))
plt.subplot(1, 4, 1)
plt.title("Original (High-Res)")
plt.imshow(imageBase)
plt.axis('off')

base_resolution_m_per_pixel = 0.5
simulate_sensor_capture(localMapInc.ortho, imageBase, base_resolution_m_per_pixel,  sensor_height_m=4000,  fov_deg=12, 
                        sensor_res=(640, 512),
                        motion_blur_pixels=1, 
                        motion_angle_deg=0)
plt.close('all')
# %% 4️⃣configure registration, SlamAnchor, navigation, mapInfrastructure
# regInc = registration(cameraParamsInc, localMapInc, [imNav.shape[0],imNav.shape[1]], rootPath, rootSave, DebugFlag, setUpNav['configReg'])

# rotation sensor

alpaRad = np.deg2rad(angle)
w = np.array([0, 0, -alpaRad])
wx = np.array([[0, -w[2], w[1]],
               [w[2], 0, -w[0]],
               [-w[1], w[0], 0]])
R = expm(wx)
R[2,2] = -1


# %% 5️⃣ loop frames
posPlane = np.array(startPos, np.float64)
x = np.linspace(-sensorSizeMM[0]/2, sensorSizeMM[0]/2, imNavSize[0])  /np.abs(localMapInc.mapResX)
y = np.linspace(-sensorSizeMM[1]/2, sensorSizeMM[1]/2, imNavSize[1])  /np.abs(localMapInc.mapResX)
X, Y = np.meshgrid(x, y)
cameraXpix = X.flatten()*np.abs(localMapInc.mapResX)/(setUpNav['camera']['pixelSize']*10**-6) + cameraParamsInc.cxx
cameraYpix = Y.flatten()*np.abs(localMapInc.mapResY)/(setUpNav['camera']['pixelSize']*10**-6) + cameraParamsInc.cyy

nameFileList = []
posPlaneList = []

#  startPos[1] lines , image [line, cols]
heigth = startPos[2] # in pixel to convert to meter need to scale by ortho resolurion 
posPlaneAxis = np.linspace(posPlane[1], localMapInc.ortho.shape[0]-4000, num=500)
fx = 300 * np.sin(posPlaneAxis/100) + startPos[0]

fig, ax = plt.subplots(1, 1 , num=10)
ax.set_title('Ortho with platform path')
ax.imshow(localMapInc.ortho, cmap='gray')
ax.scatter(fx, posPlaneAxis, s=10)
ax.set_xlim(fx[0].min()-1000, fx[0].min()+1000)
plt.show()

img_tensor = torch.from_numpy(localMapInc.ortho).float().unsqueeze(0).unsqueeze(0).cuda()  # Shape: (1, 1, H, W)

for frameNam in range(len(posPlaneAxis)):
    
    # posPlane = posPlane + np.array([0, vel, 0], np.float32) * deltaT
    posPlane = np.array([fx[frameNam], posPlaneAxis[frameNam], heigth], np.int32)
    platforWorld = localMapInc.pixel2orthoCoordinates(np.array([posPlane[0], posPlane[1]], np.int32))
    utmPos = platforWorld if platforWorld[0]>100 else localMapInc.Geo2utm(platforWorld)
    geoLoc = platforWorld if platforWorld[0]<100 else localMapInc.utm2geo(utmPos)
    
    velocityDircetion = np.array([fx[frameNam] - fx[frameNam-1], posPlaneAxis[frameNam] - posPlaneAxis[frameNam-1] ,0], np.float32) if frameNam>0 else np.array([0, 1, 0], np.float32)
    velocityDircetion = velocityDircetion/np.linalg.norm(velocityDircetion)
    velocityMagnitude = np.linalg.norm(vel)
    
    platformGEO = localMapInc.pixel2orthoCoordinates(np.array([posPlane[0], posPlane[1]], np.int32))
    utm = localMapInc.Geo2utm(platformGEO[1], platformGEO[0])

    posPlaneList.append({'posPixel': posPlane, 'GEO':platformGEO, 'utm': np.array([utm[0], utm[1], posPlane[2]*0.5], np.float32)})

    X_ = posPlane[0] + X.flatten()  # PIXEL (X,Y) - point on sensor
    Y_ = posPlane[1] + Y.flatten()  # PIXEL (X,Y) - point on sensor
    focalLengtPixel = focalLengthMM/np.abs(localMapInc.mapResX)  # [the unit is as ortho 0.5 pixel/meter]
    Z_ = np.ones((Y_.shape))*(posPlane[2] - focalLengtPixel)
    ptOnSensor = np.array([X_, Y_, Z_], np.float64)
    # ptOnSensor = R @ ptOnSensor
    
    # ponts on ray from optical center to sensorSize
    # The grid (Xground,Yground,0) is created by calculating ray from the camera to the ortho photo, the ray is calculated by using the camera parameters and the position of the camera. 
    lamda =  -posPlane[2]/(ptOnSensor[2,:]-posPlane[2]) # lamda equal where Zground ==0
    Zground = posPlane[2] + np.multiply(lamda,(ptOnSensor[2, :] - posPlane[2]))
    Yground = posPlane[1] + np.multiply(lamda,(ptOnSensor[1, :] - posPlane[1]))
    Xground = posPlane[0] + np.multiply(lamda,(ptOnSensor[0, :] - posPlane[0]))

    if DebugFlag:
        fig, ax = plt.subplots(1, 1 , num=10)
        ax.scatter(Yground_[::2,::10],Xground_[::2,::10], s=10)
        ax.scatter(posPlane[1],posPlane[0], s=20, color='red')
        ax.set_xlim(posPlane[1]-100, posPlane[1]+100)
        ax.set_ylim(posPlane[0]-100, posPlane[0]+100)

        fig, ax = plt.subplots(1, 1 , num=11)
        ax.scatter(Yground[0:10],Xground[0:10], s=10, color='red')
        ax.scatter(Yground[640: 640+10],Xground[640:640+10], s=10, color='blue')
        ax.scatter(Yground[2*640: 2*640+10],Xground[2*640:2*640+10], s=10, color='blue')
        ax.scatter(Yground[3*640: 3*640+10],Xground[3*640:3*640+10], s=10, color='blue')
        ax.set_aspect('Equal') 
        
        fig, ax = plt.subplots(1, 1 , num=12)
        ax.plot(np.diff(Yground[0:2000]), color='red')

    # print('How many pixels each pixel from the plane see on ground/ortho photo',  np.diff(Xground[0:10]).mean(), ' x ' ,np.diff(Yground).max())
    print('pixels per meter',  np.diff(Xground[0:10]).mean()*np.abs(localMapInc.mapResX), ' x ' ,np.diff(Yground).max()*np.abs(localMapInc.mapResY))

    Yground_  = Yground.reshape(imNavSize[1],imNavSize[0])
    Xground_  = Xground.reshape(imNavSize[1],imNavSize[0])
    grid_x_norm = (2 / localMapInc.ortho.shape[1]) * Xground_ - 1
    grid_y_norm = (2 / localMapInc.ortho.shape[0]) * Yground_ - 1
    
    grid_x = torch.from_numpy(grid_x_norm).float().cuda()
    grid_y = torch.from_numpy(grid_y_norm).float().cuda()
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)  
    interpolatedImg = torch.nn.functional.grid_sample(img_tensor, grid, mode='bilinear', align_corners=True) 
    interpolatedImg = interpolatedImg.squeeze().cpu().numpy()   
    
    ResInPixels2meter = np.diff(Xground[0:10]).mean()*np.abs(localMapInc.mapResX)
    
    velocityVec = velocityMagnitude*velocityDircetion
    interpolatedImgBlurMotion = apply_motion_blur(interpolatedImg,  velocityVec, exposureTime, ResInPixels2meter)

    if DebugFlag:
        fig, ax = plt.subplots(1, 2 , num=13)
        ax[0].set_title('interpolated image')
        ax[0].imshow(interpolatedImg, cmap='gray')

        ax[1].set_title('interpolated image with motion blur')
        ax[1].imshow(interpolatedImgBlurMotion, cmap='gray')


    
    if frameNam==0 and runPNPtest:
        indRand = np.random.randint(0,Yground.shape[0], 40)
        pt2TestPNP = np.array([[Xground[ind],Yground[ind], 0]  for ind in indRand], np.float32)
        ptOnSensorTestPNP = np.array([[cameraXpix[ind], cameraYpix[ind]]  for ind in indRand], np.float32)

        import pickle
        pickleData = {'ptOnSensorTestPNP': ptOnSensorTestPNP, 'pt2TestPNP': pt2TestPNP, 'posPlane': posPlane, 'cameraParamsInc': cameraParamsInc, 'localMapInc': localMapInc}
        # Specify the filename for your pickle file
        filename = str(filePath) + '/run_exmaple2pnp.pkl'

        try:
            # Open the file in binary write mode ('wb')
            with open(filename, 'wb') as file:
                # Use pickle.dump() to serialize and save the data to the file
                pickle.dump(pickleData, file)
            print(f"Data successfully saved to '{filename}'")

        except Exception as e:
            print(f"An error occurred while saving the pickle file: {e}")
    
    if runPNPtest:
        # %% Test projection 
        indPt = 5
        PtSensor = np.array([ptOnSensorTestPNP[indPt,0], ptOnSensorTestPNP[indPt,1], 1], np.float32)
        PtGd = np.array([pt2TestPNP[indPt,0], pt2TestPNP[indPt,1], 0], np.float32)
        u = R@(PtGd-posPlane)
        u=u/u[2]
        print('Estimate pixel = ', cameraParamsInc.K@u)
        print('True pixel = ', PtSensor)
        print('Error = ', PtSensor-cameraParamsInc.K@u)
        
        # %% Estimate position on ortho pixel coordinate
        ptOnSensorTestPNP_ = ptOnSensorTestPNP.copy()
        ptOnSensorTestPNP_[:, 1] = cameraParamsInc.K[1,2]*2 - ptOnSensorTestPNP[:, 1] 
        success, rotation_vector, translation_vector = cv2.solvePnP(objectPoints=pt2TestPNP, imagePoints=ptOnSensorTestPNP_, cameraMatrix=cameraParamsInc.K,
                                                            distCoeffs=np.zeros((4,1)),flags=cv2.SOLVEPNP_ITERATIVE)  #SOLVEPNP_ITERATIVE, SOLVEPNP_EPNP
        mRot = cv2.Rodrigues(np.asarray(rotation_vector,np.float64))[0]
        vC = -mRot.transpose()@translation_vector.squeeze()   
        vCpixel = vC
        print(vC)
        print(vC-posPlane)
        projected_pts, _ = cv2.projectPoints(pt2TestPNP, rotation_vector, translation_vector, cameraParamsInc.K, None)
        
        ## meter no utm
        # ptOnSensorTestPNP_[:, 1] = cameraParamsInc.K[1,2]*2 - ptOnSensorTestPNP[:, 1] 
        # cameraParamsInc.Kutm[0,0] = cameraParamsInc.K[0,0]
        # cameraParamsInc.Kutm[1,1] = cameraParamsInc.K[1,1]
        # success, rotation_vector, translation_vector = cv2.solvePnP(objectPoints=pt2TestPNP*np.abs(localMapInc.mapResY), imagePoints=ptOnSensorTestPNP_, cameraMatrix=cameraParamsInc.K,
        #                                                     distCoeffs=np.zeros((4,1)),flags=cv2.SOLVEPNP_ITERATIVE)  #SOLVEPNP_ITERATIVE, SOLVEPNP_EPNP
        # mRot = cv2.Rodrigues(np.asarray(rotation_vector,np.float64))[0]
        # vC = -mRot.transpose()@translation_vector   
        # print(vC)
        
        # %% UTM
        pt2TestPNP = pt2TestPNP.astype(np.float64)
        ptOnSensorTestPNP_ = ptOnSensorTestPNP_.astype(np.float64)
        # Estimate position on UTM
        utm = localMapInc.pixel2orthoCoordinates(np.array([startPos[0], startPos[1]], np.int32))
        pt2TestPNPutm = [localMapInc.pixel2orthoCoordinates(pt) for  pt in list(pt2TestPNP)]
        pt2TestPNPutm = np.array([np.array([pt[0], pt[1], 0], np.float32) for pt in pt2TestPNPutm], np.float32)

        print('Must normlize opencv do not do that !!!!!!!!!!!!!!!!')
        mean_utm = np.mean(pt2TestPNPutm, axis=0)                       # 1. Compute mean (centroid) of the 3D points
        pt2_utm_centered = pt2TestPNPutm - mean_utm                     # 2. Shift points to be centered at zero
        max_dist = np.max(np.linalg.norm(pt2_utm_centered, axis=1))     # 3. Find the maximum absolute distance from the centroid
        scale = 1.0 / max_dist                                          # 4. Scale points to fit within a reasonable range (e.g., [-1, 1])
        pt2_utm_normalized = pt2_utm_centered * scale
        
        success_utm, rotation_utm, translation_utm = cv2.solvePnP(objectPoints=pt2_utm_normalized, imagePoints=ptOnSensorTestPNP, cameraMatrix=cameraParamsInc.K.astype(np.float64),
                                                            distCoeffs=np.zeros((4,1)),flags=cv2.SOLVEPNP_ITERATIVE  )  #SOLVEPNP_ITERATIVE, SOLVEPNP_EPNP, SOLVEPNP_AP3P

        mRot_utm = cv2.Rodrigues(np.asarray(rotation_utm,np.float64))[0]
        vC = -mRot_utm.transpose()@translation_utm   
        vC_utm = vC/ scale + mean_utm.reshape(3, 1)
        print(vC_utm)
        pixelLoc = localMapInc.orthoCoordinatesGEO2pixel([vC_utm[1], vC_utm[0]]).squeeze()
        print('Error pos location in meter ', vCpixel[0:2] - np.array([pixelLoc[1], pixelLoc[0]]))
        # %% Plot
    if DebugFlag:
        fig, ax = plt.subplots(1,2, num=1)
        ax[0].imshow(localMapInc.ortho, cmap='gray')
        ax[0].scatter(pt2TestPNP[:,0], pt2TestPNP[:,1], s=5, c='r')
        ax[1].imshow(interpolatedImgBlurMotion, cmap='gray')
        ax[1].scatter(ptOnSensorTestPNP[:,0], ptOnSensorTestPNP[:,1], s=5,c='r')
    
        #----  Display Results ---------- 
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 2)
        plt.title('Original Image')
        plt.imshow(localMapInc.ortho[:,:], cmap='gray')

        plt.subplot(1, 2, 1)
        plt.title('Interpolated (Fully Irregular Grid)')
        plt.imshow(interpolatedImgBlurMotion, cmap='gray')

    cv2.imwrite(rootSave + '/frames/' + str(frameNam).zfill(4) + '.png', interpolatedImgBlurMotion)
    nameFileList.append( str(frameNam).zfill(4) + '.png')
    
# np.save('posPlaneList.npy', np.array(posPlaneList, np.float32))


my_dict = {'name': nameFileList, 'pos': posPlaneList}
import pickle
# Save the dictionary to a pickle file
with open(rootSave + 'posPlaneWithFileNames.pkl', 'wb') as f:  # 'wb' for binary write
    pickle.dump(my_dict, f)





# # Load the dictionary from the pickle file
# with open('my_dict.pkl', 'rb') as f:  # 'rb' for binary read
#     loaded_dict = pickle.load(f)

# print(loaded_dict)

# print(loaded_dict)

