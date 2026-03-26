import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from os import listdir
from os.path import isfile, join
import pickle
import cv2
import pandas as pd

from mapUtils.TFWread import mapInfrastructure


root= 'C:/Users/Almog/OneDrive - Israel Aerospace Industries/Documents/Almog/data/session_2026-01-04_15-02-09_376/trajectories/trajec0001/'


orthoFile = [fileName for fileName in os.listdir(root + '/ortho/')  if fileName[-4:]=='.tif' ][0]
ortho_  = cv2.imread(root + '/ortho/' + orthoFile)
mapIntra = mapInfrastructure(root + 'ortho/', [], [], [])  # init class
mapIntra.initInfrastructure()
localMapInc = mapIntra.returnTFWcloseTOaimLocation([0.0, 0.0])


debugFile = np.sort(np.array([(fileName[5:fileName.find('.')]) for fileName in os.listdir(root + '/Debug/')], np.int32))
file = open(root + '/Debug/debug' + str(debugFile[-1]) + '.p', 'rb')
data = pickle.load(file)
file.close()


# Note: nav is not from the pickle file, but from the  main script, therfore need to run in debug and set the startImageInd
if 'eigenvalues' in data['nav_pnp_List'][0]:
    navPosDataAnchorPNP_norm_eigenvalues = np.array([np.linalg.norm(pnpR['eigenvalues']) for pnpR in data['nav_pnp_List']], np.float32)  
navPosDataAnchorPNP_indFrame = np.array([pnpR['indFrame'] for pnpR in data['nav_pnp_List']], np.int32)  
navPosDataAnchorPNP_Rot = np.array([pnpR['Rot'] for pnpR in data['nav_pnp_List']], np.float32)  
navPosDataAnchorPNP = np.array([pnpR['pnpPos'] for pnpR in data['nav_pnp_List']], np.float32)  
navPosDataAnchorPNPCorners = np.array([pnpR['conerPtOnGround'] for pnpR in data['nav_pnp_List']], np.float32).reshape(-1, 3)


# PNP result drow projection
fig, ax = plt.subplots(1,1, num=98)
ax.imshow(cv2.cvtColor(ortho_,cv2.COLOR_BGR2RGB))
ax.scatter(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1], color='r', label='optical', s=1/4)

if 'gps.csv' in os.listdir(root):

    gps_csv_path = root+ 'gps.csv'
    gpsData = pd.read_csv(gps_csv_path)
    gpsGeo = gpsData[['latitude', 'longitude']].values
    gpsUTM = np.array([localMapInc.myProj(lon, lat) for lat, lon in gpsGeo])  # returns (easting, northing)
    gpsPixel = np.array([localMapInc.orthoCoordinatesGEO2pixel(np.array([utm[1], utm[0]])) for utm in gpsUTM])  # [northing, easting]
    ax.scatter(gpsPixel[:, 1], gpsPixel[:, 0], color='g', label='GPS', s=1/8)
    ax.set_xlim(0, localMapInc.ortho.shape[1])
    ax.set_ylim(localMapInc.ortho.shape[0],0) 
    ax.legend()


