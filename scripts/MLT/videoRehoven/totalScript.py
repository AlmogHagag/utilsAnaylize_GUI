import subprocess
import json
import pickle
import os
import numpy as np
import cv2
import os
print(os.getcwd())
os.chdir("..")
print(os.getcwd())
import sys
from pyproj import Proj
from scipy.ndimage import rotate as rotate_imageSCP

# Main path
rootPath = 'C:/Users/850503/Documents/Almog/navigation/navIAI/'
sys.path.append(rootPath)

from datetime import datetime, timedelta
from findOrtho import find_tfw_for_location
from scriptMetaData import main, rotationPlaneToCamera, calculate_bearing, geodetic_to_ned
import matplotlib.pyplot as plt
from mapUtils.TFWread import mapInfrastructure
from mpl_toolkits.mplot3d import Axes3D

setUpNav= {'ROIsizePixels':  1000}

def calucateProjection(jsonFile, metaAndFrame, imageType, localMapInc=[],  DebugFlag=False):
    
    folder_path = os.path.join(metaAndFrame, jsonFile[0:-5])
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    print(jsonFile)
    with open(os.path.join(metaAndFrame, jsonFile), 'r') as f:
        data = json.load(f)
    data['frameName'] = jsonFile.split('.')[0]
    
    I = cv2.imread(os.path.join(metaAndFrame, jsonFile[:-4] + imageType) )
    
    if DebugFlag:
        fig, ax = plt.subplots(1,1, num=98)
        ax.imshow(cv2.cvtColor(I, cv2.COLOR_BGR2RGB))
        ax.set_title('sensor image '+ data['frameName'])
    
    index = data['orthoPath'].rfind('/')
    orthoPath = data['orthoPath'][0:index] + '/'
    
    tfw_path = data['orthoPath']
    if not os.path.exists(tfw_path):
        tfw_path = tfw_path.split('Ortho2018')[0] + 'Jer_Ortho2018/' + tfw_path.split('\\')[1]  # need to fix the path to the ortho
    
    
    with open(tfw_path, 'r') as f:
        lines = [float(line.strip()) for line in f if line.strip()]
    A, B, C, D, E, F = lines
    
    FrameCenterLatitude = float(data['Frame Center Latitude'].split(' ')[0])
    FrameCenterLongitude = float(data['Frame Center Longitude'].split(' ')[0])
    myProj = Proj(proj='utm', zone=36, ellps='WGS84')
    UTMcoordinateFrame = np.array([myProj(FrameCenterLongitude, FrameCenterLatitude)], np.float32).squeeze(0)
    UTMcoordinateFrame = np.array([UTMcoordinateFrame[1], UTMcoordinateFrame[0]])
    
    mapIntra = mapInfrastructure(orthoPath, [], [], setUpNav)  # init class
    mapIntra.initInfrastructure()
    if localMapInc == []:
        localMapInc = mapIntra.returnTFWcloseTOaimLocation(UTMcoordinateFrame, setUpNav['ROIsizePixels'])
    pixelPosFrame = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinateFrame).astype(int)

    cutOrthoLine = max([localMapInc.ortho.shape[0], pixelPosFrame[0]+1500])
    cutOrthoCol = max([localMapInc.ortho.shape[1], pixelPosFrame[1]+1500])    
    partOrtho = localMapInc.ortho[0:cutOrthoLine, 0:cutOrthoCol, :  ]
    
    mapSize = int(float(data['Target Width'])*np.abs(localMapInc.mapResX)*1.5)*10
    cutImageLineHigh = min([partOrtho.shape[0], pixelPosFrame[0]+mapSize])
    cutImageColHigh = min([partOrtho.shape[1], pixelPosFrame[1]+mapSize])
    cutImageLineLow = max([0, pixelPosFrame[0]-mapSize])
    cutImageColLow = max([0, pixelPosFrame[1]-mapSize])
    mapOrtho = partOrtho[cutImageLineLow: cutImageLineHigh, cutImageColLow:cutImageColHigh  ,: ]
    
    figMapClip, ax = plt.subplots(1,1, num=199)
    ax.imshow(cv2.cvtColor(mapOrtho, cv2.COLOR_BGR2RGB))
    cv2.imwrite(os.path.join(folder_path, jsonFile[:-5] + '_ortho.png'), mapOrtho)
    
    gpsLatitude = float(data['GPS Latitude'].split(' ')[0])
    gpsLongitude = float(data['GPS Longitude'].split(' ')[0])
    UTMcoordinatePlane = np.array([myProj(gpsLongitude, gpsLatitude)], np.float32).squeeze(0)  # 69..., 35...
    UTMcoordinatePlane = np.array([UTMcoordinatePlane[1], UTMcoordinatePlane[0]])  # Swap to (y, x) for pixel conversion
    pixelCurrentPlane = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinatePlane).astype(int)   # 35..., 69...
           
    UTMcoordinateCornersList = []
    pixelConers = []
    for ii in range(1,5):
        strCornerLongitude = 'Corner Longitude ' + str(ii)
        strCornerLatitude = 'Corner Latitude ' + str(ii)  
        UTMcoordinateConer = np.array(  myProj(float(data[strCornerLongitude].split(' ')[0]),  float(data[strCornerLatitude].split(' ')[0])  ), np.float32)
        UTMcoordinateCornersList.append(np.array([UTMcoordinateConer[1], UTMcoordinateConer[0]]) ) # Swap to (y, x) for pixel conversion
        UTMcoordinateConer = np.array([UTMcoordinateConer[1], UTMcoordinateConer[0]])

        pixelCurrentConer = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinateConer).astype(int)
        pixelConers.append(pixelCurrentConer)
        
    pixelConers = np.array(pixelConers, np.float32)  
    disHorzontal = ( np.sum  (pixelConers[0,:]- pixelConers[3,:])**2)**0.5
    disvertical = (np.sum (pixelConers[0,:]- pixelConers[1,:])**2)**0.5
    scaleOnCols = I.shape[1]/(disHorzontal *np.abs(localMapInc.mapResX))
    scaleOnRows = I.shape[0]/(disvertical *np.abs(localMapInc.mapResX))
    scaleOnCols = 2
    scaleOnRows = 2
    I = cv2.resize(I, (int(I.shape[1]/scaleOnCols), int(I.shape[0]/scaleOnRows)), interpolation=cv2.INTER_LINEAR)
    
    UTMcoordinateCornersList = np.array(UTMcoordinateCornersList, np.float32)
    disHorzontal = ( np.sum  (UTMcoordinateCornersList[0]- UTMcoordinateCornersList[3])**2)**0.5
    disvertical = (np.sum (UTMcoordinateCornersList[0]- UTMcoordinateCornersList[1])**2)**0.5

    disOnGround = np.sum((UTMcoordinateFrame - UTMcoordinatePlane)**2)**0.5
    h = float(data["Frame Center Elevation"].split(' ')[0])
    gpsAltitude = float(data['GPS Altitude'].split(' ')[0])

    # SlantRangeEst = ((gpsAltitude-h)**2 + disOnGround**2)**0.5
    SlantRange = float(data["Slant Range"])

    # count = 1
    # figConers, ax = plt.subplots(1,1, num=1999)
    # for pt in UTMcoordinateCornersList:
    #     ax.plot(pt[1], pt[0], 'ro', markersize=5)
    #     ax.text(pt[1], pt[0], str(count), fontsize=8, color='red')   
    #     count += 1
    # ax.set_aspect('equal', adjustable='box')

    yawView = float(data['Horizontal Field Of View'])*180/np.pi
    
    gpsLatitude = float(data['GPS Latitude'].split(' ')[0])
    gpsLongitude = float(data['GPS Longitude'].split(' ')[0])

    gpsTrack = float(data['GPS Track'])
    SensorAzimuth = float(data['Sensor Relative Azimuth Angle'])
    SensorElevation = float(data['Sensor Relative Elevation Angle'])
    SensorRoll = float(data['Sensor Relative Roll Angle'])

    angleFromNorth = gpsTrack +  SensorAzimuth
    rotated_img, rot_matrix, offset = rotate_imageSCP(I, -angleFromNorth)  # rotate_imageSCP/rotate_image

    if DebugFlag:
        fig, ax = plt.subplots(1,1, num=66)
        ax.imshow(cv2.cvtColor(rotated_img, cv2.COLOR_BGR2RGB))
        ax.set_title('sensor image')    
    
    cv2.imwrite(os.path.join(folder_path, jsonFile[:-5] + '_rotated.png'), rotated_img)
    
    DebugFlag = 1
    if DebugFlag :#and False:
        
        FrameCenterElevation = float(data["Frame Center Elevation"].split(' ')[0])
        opticalAxis = geodetic_to_ned(gpsLongitude, gpsLatitude, gpsAltitude, FrameCenterLongitude, FrameCenterLatitude, FrameCenterElevation)
        opticalAxis = opticalAxis/np.linalg.norm(opticalAxis)
        
        Rplane, Rcam, R_sensor_elevation, R_sensor_azimuth = rotationPlaneToCamera(data)
        planeDirection = Rplane@np.array([1,0,0])
        opticalAxis = Rcam @ planeDirection
        opticalAxis = R_sensor_elevation.T @ R_sensor_azimuth @ planeDirection
        opticalAxis = np.array([opticalAxis[1], opticalAxis[0], -opticalAxis[2]], np.float32)
                
        # Azimuth = calculate_bearing(FrameCenterLatitude, FrameCenterLongitude,gpsLatitude,gpsLongitude) # Azimuth 
        # elevation = np.arccos(float(data['GPS Altitude'].split(' ')[0])/float(SlantRange))*180/np.pi
        UTMcoordinatePlane = np.array([myProj(gpsLongitude, gpsLatitude)], np.float32).squeeze(0)
        pixelPosFrame = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinateFrame).astype(int)

        UTMcoordinatePlane = np.array([UTMcoordinatePlane[1], UTMcoordinatePlane[0]])  # Swap to (y, x) for pixel conversion
        pixelCurrentPlane = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinatePlane).astype(int)
        
        disOnGround = np.sum((UTMcoordinateFrame - UTMcoordinatePlane)**2)**0.5
        h = float(data["Frame Center Elevation"].split(' ')[0])
        gpsAltitude = float(data['GPS Altitude'].split(' ')[0])
        SlantRangeEst = ((gpsAltitude-h)**2 + disOnGround**2)**0.5

        pixelPlane = []
        jsonFiles  = [fileName for fileName in os.listdir(metaAndFrame) if fileName.endswith('.json')  and not fileName.endswith('json.json')]
        opticalAxisList = []
        planePosPixels = []
        groundPtList = []
        for jsonFile in jsonFiles:
            with open(os.path.join(metaAndFrame, jsonFile), 'r') as f:
                data_ = json.load(f)           
            # opticalAxisMLT = geodetic_to_ned(gpsLongitude, gpsLatitude, gpsAltitude, FrameCenterLongitude, FrameCenterLatitude, FrameCenterElevation)
            # opticalAxisMLT = opticalAxis/np.linalg.norm(opticalAxis)
        
            Rplane, Rcam, R_sensor_elevation, R_sensor_azimuth = rotationPlaneToCamera(data_)
            planeDirection = Rplane@np.array([1,0,0])
            opticalAxis = Rcam @ planeDirection
            opticalAxis = R_sensor_azimuth.T @ R_sensor_elevation.T @  planeDirection

            opticalAxis = R_sensor_elevation.T @ R_sensor_azimuth @ planeDirection
            opticalAxis = np.array([opticalAxis[1], opticalAxis[0], -opticalAxis[2]], np.float32)
            
            if 'GPS Latitude' not in data or 'GPS Longitude' not in data:
                continue
            gpsLatitude = float(data_['GPS Latitude'].split(' ')[0])
            gpsLongitude = float(data_['GPS Longitude'].split(' ')[0])
            gpsAltitude = float(data_['GPS Altitude'].split(' ')[0]) - float(data["Frame Center Elevation"].split(' ')[0])


            UTMcoordinatePlane = np.array([myProj(gpsLongitude, gpsLatitude)], np.float32).squeeze(0)
            UTMcoordinatePlane = np.array([UTMcoordinatePlane[1], UTMcoordinatePlane[0]])  # Swap to (y, x) for pixel conversion
            pixel = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinatePlane).astype(int)
            opticalAxisList.append(opticalAxis)
            pixelPlane.append(pixel)
            pos = np.array([pixel[0], pixel[1], gpsAltitude*np.abs(localMapInc.mapResX)])
            planePosPixels.append(pos)  # Store as (y, x) for pixel conversion

            if np.abs(opticalAxis[2]) > 1e-6:
                t = -pos[2] / opticalAxis[2]
                grPt = pos + t * opticalAxis   
                groundPtList.append(grPt)
            
        planePosPixels = np.array(planePosPixels, np.float32)
        pixelPlane = np.array(pixelPlane, np.float32)
        opticalAxisList = np.array(opticalAxisList, np.float32)
        groundPtList = np.array(groundPtList, np.float32)
        
        
        # Plot all opticalAxisList as direction vectors from (0,0,0)
        fig, ax = plt.subplots(1,1, num=251)
        ax.quiver(planePosPixels[:, 0], planePosPixels[:, 1], opticalAxisList[:, 0], opticalAxisList[:, 1])
        
        fig3d = plt.figure(num=252)
        ax3d = fig3d.add_subplot(111, projection='3d')
        ax3d.quiver(planePosPixels[:, 0], planePosPixels[:, 1], planePosPixels[:, 2], opticalAxisList[:, 0], opticalAxisList[:, 1], opticalAxisList[:, 2],
                     length=100, color='m', normalize=False)
        ax3d.set_xlim(np.min(planePosPixels[0,0])-500, np.max(planePosPixels[0,0])+1500)
        ax3d.set_ylim(np.min(planePosPixels[0,1])-500, np.max(planePosPixels[0,1])+1500)
        ax3d.set_zlim(np.min(planePosPixels[0,2])-500, np.max(planePosPixels[0,2])+1500)
                
        
        fig_3d = plt.figure(num=200)
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        ax_3d.plot(planePosPixels[:,0], planePosPixels[:,1], planePosPixels[:,2], marker='o', color='b', label='Plane Trajectory')
        ax_3d.quiver(planePosPixels[:, 0], planePosPixels[:, 1], planePosPixels[:, 2], opticalAxisList[:, 0], opticalAxisList[:, 1], opticalAxisList[:, 2],
                     length=10, color='r', normalize=False)
        ax_3d.plot(groundPtList[:,0], groundPtList[:,1], groundPtList[:,2], marker='o', color='g', label='Ground Intersections (z=0)')
        for i in range(len(planePosPixels)):
            ax_3d.text(groundPtList[i,0], groundPtList[i,1], groundPtList[i,2], str(i), fontsize=5, color='blue')

        ax_3d.set_xlabel('X (pixel)'); ax_3d.set_ylabel('Y (pixel)');  ax_3d.set_zlabel('Elevation (scaled)');  ax_3d.set_title('3D Trajectory of the Plane')
        ax_3d.legend()
        ax_3d.set_xlim(np.min(planePosPixels[:,1])-5000, np.max(planePosPixels[:,1])+5000)
        ax_3d.set_ylim(np.min(planePosPixels[:,0])-5000, np.max(planePosPixels[:,0])+5000)
        ax_3d.set_zlim(0, np.max(planePosPixels[:,2])+200)
        ax_3d.set_box_aspect([np.ptp(planePosPixels[:,1]), np.ptp(planePosPixels[:,0]), np.ptp(planePosPixels[:,2])])
        plt.show()
        
        figGround = plt.figure(num=300)
        axGround = figGround.add_subplot(111, projection='3d')
        axGround.plot(planePosPixels[:,1], planePosPixels[:,0], planePosPixels[:,2], marker='o', color='b', label='Plane Trajectory')
        axGround.plot(groundPtList[:,1], groundPtList[:,0], groundPtList[:,2], marker='x', color='g', label='Ground Intersections (z=0)')
        plt.show()
        

        UTMcoordinateFrame = np.array([myProj(gpsLongitude, gpsLatitude)], np.float32).squeeze(0)
        UTMcoordinateFrame = np.array([UTMcoordinateFrame[1], UTMcoordinateFrame[0]])  # Swap to (y, x) for pixel conversion
        pixelFrame = localMapInc.orthoCoordinatesGEO2pixel(UTMcoordinateFrame).astype(int)
        pixelPlane = np.array(pixelPlane)
        
        # vecPlane2Frame = pixelPosFrame - pixelCurrentPlane
        # vecPlane2FrameUTM = UTMcoordinateFrame - UTMcoordinatePlane
        # north = np.array([1, 0])
        # angle = np.arccos(vecPlane2Frame@ north/ (np.linalg.norm(north) * np.linalg.norm(vecPlane2Frame)))*180/np.pi
        
        theta = np.deg2rad(angleFromNorth % 360)
        rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta),  np.cos(theta)]])
        rotated_vector = rotation_matrix @ np.array([1, 0])
        
        cutOrthoLine = max([localMapInc.ortho.shape[0], pixelPosFrame[0]+500])
        cutOrthoCol = max([localMapInc.ortho.shape[1], pixelPosFrame[1]+500])
        partOrtho = localMapInc.ortho[0:cutOrthoLine, 0:cutOrthoCol, :  ]

        fig, ax = plt.subplots(1,1, num=99)
        ax.imshow(cv2.cvtColor(partOrtho, cv2.COLOR_BGR2RGB))
        ax.scatter(pixelPlane[:,1], pixelPlane[:,0], s=10, color='red')
        ax.text(pixelPlane[0,1], pixelPlane[0,0], 'First Frame', fontsize=8, color='red')
        ax.scatter(pixelPosFrame[1], pixelPosFrame[0], s=20, color='blue')

        ax.text(pixelCurrentPlane[1], pixelCurrentPlane[0], data['frameName'], fontsize=18, color='blue')
        ax.text(pixelPosFrame[1], pixelPosFrame[0], data['frameName'], fontsize=18, color='blue')
        vec_length = 10
        plt.quiver(pixelCurrentPlane[1], pixelCurrentPlane[0], rotated_vector[1]*vec_length, rotated_vector[0]*vec_length, scale=30)  # ax.quiver(x_pos, y_pos, x_dir, y_dir, color) 
        ax.scatter(pixelConers[:,1], pixelConers[:,0], s=10, color='red')
        ax.scatter(pixelConers[0,1], pixelConers[0,0], s=20, color='blue')
        ax.text(pixelConers[0,1], pixelConers[0,0], 'Corner 1', fontsize=8, color='red')
        ax.text(pixelConers[1,1], pixelConers[1,0], 'Corner 2', fontsize=8, color='red')
        ax.text(pixelConers[2,1], pixelConers[2,0], 'Corner 3', fontsize=8, color='red')   
        ax.text(pixelConers[3,1], pixelConers[3,0], 'Corner 4', fontsize=8, color='red')
        
        # Make a longer quiver arrow by increasing vec_length
        # long_vec_length = 100
        # plt.quiver(pixelCurrentPlane[1], pixelCurrentPlane[0], rotated_vector[1]*long_vec_length, rotated_vector[0]*long_vec_length, 
                #    color='green', angles='xy', scale_units='xy', scale=10, width=0.005)
        mapSize = 500
        figMapClip, ax = plt.subplots(1,1, num=199)
        ax.imshow(cv2.cvtColor(partOrtho[pixelPosFrame[0]-mapSize:pixelPosFrame[0]+mapSize, pixelPosFrame[1]-mapSize:pixelPosFrame[1]+mapSize  ,: ], cv2.COLOR_BGR2RGB))
        cv2.imwrite(os.path.join(folder_path, jsonFile[:-5] + '_ortho.png'), partOrtho[pixelPosFrame[0]-mapSize:pixelPosFrame[0]+mapSize, pixelPosFrame[1]-mapSize:pixelPosFrame[1]+mapSize  ,: ])
        figMapClip.savefig(os.path.join(metaAndFrame, jsonFile[0:-5] + '.png'), dpi=600)
        plt.show()
        
        ax.set_title('ortho with all frames')
    
    return localMapInc
    
if __name__=='__main__':
    
    orthoPath = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/maps/'
    exiftool_path = r"C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/navigation/softwares/exiftool-13.29_64/exiftool.exe"
    rootSorce = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/sourceVideos/'
    root = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/'
    
    '''
    1. The loop get ts videos and extract metadata to json file using exiftool tool, if json file does not exist.
    2. After having json file syncornize the frames to metadata, using json.
    3. Create metadata to each frame we choose the metadata contain geo location angles and hopefully path to ortho photo to register the frame. 
    '''    
    # main(orthoPath, root, rootSorce, exiftool_path)

    metaAndFrame = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/Videos to MBT/'
    folderName = '2_main_CUT/'
    # folderName = 'Day_easy_26_27/'
    # folderName = '15_sec/'
    metaAndFrame = os.path.join(metaAndFrame, folderName)
    
    
    file  = [fileName for fileName in os.listdir(metaAndFrame) if fileName.endswith('.json')  and not fileName.endswith('json.json')   ]
    imageType  = [fileName.split('.')[1] for fileName in os.listdir(metaAndFrame) if fileName.split('.')[0]==file[0][:-5] and fileName.endswith('.jpg') ]
    localMapInc = []
    DebugFlag = 1

    for ind in range(40, len(file),5):
        localMapInc = calucateProjection(file[ind], metaAndFrame, imageType[0], localMapInc, DebugFlag=DebugFlag)
        plt.close('all')
        print('Done with file: ', file[ind], ' i', ind)
        # run registration you can use match2Frames.py
    
    
    # After run calucateProjection run C:\Users\850503\Documents\Almog\navigation\navIAI\scripts\matchesLoftr\match2FrameFun.py to register the frames
    # matchFrames(pathFrames, fileName, pathSave, navParams, regInc)