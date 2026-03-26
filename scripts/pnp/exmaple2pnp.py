'''Run with micromamba testPy11, python 3.11.9, run with cuda'''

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

import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import copy
from scipy.linalg import expm
from os import listdir
from os.path import isfile, join
from colorama import Fore, Back, Style
import pickle
import pathlib

# %% load data 
filePath = pathlib.Path(__file__).parent.resolve()
filename = str(filePath) + '/run_exmaple2pnp.pkl'
try:
    # Open the file in binary read mode ('rb')
    with open(filename, 'rb') as file:
        # Use pickle.load() to deserialize and load the data
        loaded_data = pickle.load(file)
    print(f"Data successfully loaded from '{filename}'")
    print(loaded_data)

except FileNotFoundError:
    print(f"Error: File '{filename}' not found.")
except Exception as e:
    print(f"An error occurred while loading the pickle file: {e}")
ptOnSensorTestPNP = loaded_data['ptOnSensorTestPNP']
pt2TestPNP = loaded_data['pt2TestPNP']
posPlane =  loaded_data['posPlane'] 
localMapInc =  loaded_data['localMapInc']
cameraParamsInc = loaded_data['cameraParamsInc']

# %% Test projection 
indPt = 5
R = np.eye(3)
R[2,2] = -1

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
print('Note: running on pixel coordinate in 3d the sensor pixel in Y axis flip  ynew = imageSize(512.0) - y  coonfiguration change when 3d points are pixels in order to save right coordinate system ')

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
# utm = localMapInc.pixel2orthoCoordinates(np.array([startPos[0], startPos[1]], np.int32))
pt2TestPNPutm = [localMapInc.pixel2orthoCoordinates(pt) for  pt in list(pt2TestPNP)]
pt2TestPNPutm = np.array([np.array([pt[0], pt[1], 0], np.float32) for pt in pt2TestPNPutm], np.float32)

print('Must normlize opencv do not do that !!!!!!!!!!!!!!!!')
mean_utm = np.mean(pt2TestPNPutm, axis=0)                       # 1. Compute mean (centroid) of the 3D points
pt2_utm_centered = pt2TestPNPutm - mean_utm                     # 2. Shift points to be centered at zero
max_dist = np.max(np.linalg.norm(pt2_utm_centered, axis=1))     # 3. Find the maximum absolute distance from the centroid
scale = 1.0 / max_dist                                          # 4. Scale points to fit within a reasonable range (e.g., [-1, 1])
pt2_utm_normalized = pt2_utm_centered * scale

print('Note: by running 3d pt as utm coordinate the sensor pixel should not be flip y axis')
print('Note: by running utm coordinate, normlize is must')

success_utm, rotation_utm, translation_utm = cv2.solvePnP(objectPoints=pt2_utm_normalized, imagePoints=ptOnSensorTestPNP, cameraMatrix=cameraParamsInc.K.astype(np.float64),
                                                    distCoeffs=np.zeros((4,1)),flags=cv2.SOLVEPNP_ITERATIVE  )  #SOLVEPNP_ITERATIVE, SOLVEPNP_EPNP, SOLVEPNP_AP3P

mRot_utm = cv2.Rodrigues(np.asarray(rotation_utm,np.float64))[0]
vC = -mRot_utm.transpose()@translation_utm   
vC_utm = vC/ scale + mean_utm.reshape(3, 1)
print(vC_utm)
pixelLoc = localMapInc.orthoCoordinatesGEO2pixel([vC_utm[1], vC_utm[0]]).squeeze()
print('Error pos location in meter ', vCpixel[0:2] - np.array([pixelLoc[1], pixelLoc[0]]))