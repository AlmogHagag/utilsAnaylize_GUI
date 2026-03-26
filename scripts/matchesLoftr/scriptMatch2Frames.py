'''Run with micromamba testPy11, python 3.11.9, run with cuda'''

import os
os.chdir("..")
import sys

# Main path
rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'

sys.path.insert(1, rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.insert(1, 'C:/Users/850503/Documents/Almog/navigation/navIAI/')
sys.path.append('C:Users/oper/Documents/Nav/SatelliteMapTranslPix2Pix-GAN/python_for_microscopists-master/')
# from mayavi.mlab import *
from scipy.interpolate import griddata
from cvUtils.basicCVutils import rotate_image
from cvUtils.cameraPose import TryOpt, PoseUsingHomography, normlizePtBeforePNP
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
framePath = root + '/minute_9_sec_2_step_1_ayalize/'


'''--------------------------------------------------------------------------'''
pathFrames = framePath + '/frames/'
if not os.path.exists(framePath + '/saveMatches/'):
    os.mkdir(framePath + '/saveMatches/')
if not os.path.exists(framePath + '/savePickle/'):
    os.mkdir(framePath + '/savePickle/')
if not os.path.exists(framePath + '/targetMark/'):
    os.mkdir(framePath + '/targetMark/')
if not os.path.exists(framePath + '/createVideo/'):
    os.mkdir(framePath + '/createVideo/')
    
print(os.path.dirname(os.path.abspath(__file__)))
pathSave =  framePath + '/saveMatches/'    
DebugFlag = 1
fileType = listdir(pathFrames)[0][-4:]
videoFrames = np.sort([int(f[0:-4]) for f in listdir(pathFrames) if isfile(join(pathFrames, f))])
videoFrames =  [str(ele) + fileType  for ele in videoFrames]
videoFrames = ([f for f in listdir(pathFrames) if isfile(join(pathFrames, f))])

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
angle = -60
rescale = range(1,5)
im1 = cv2.imread(pathFrames + videoFrames[0])
regInc = registration([], [], [im1.shape[0],im1.shape[1]],matchesAlgo,pathSave,DebugFlag)
regInc.rootSave = pathSave
anchorStatus = True
displacementOrtho = [0,0]
'''--------------------------------------------------------------------------'''
imNav = cv2.imread(pathFrames + videoFrames[0])
camera_matrix = np.array([   [2*imNav.shape[1]/2, 0, imNav.shape[1]/2]   , [0, 2*imNav.shape[1]/2, imNav.shape[0]/2], [0.0, 0.0, 1]])
'''--------------------------------------------------------------------------'''
pathOrtho = framePath + '/ortho/'
orthoFramesName = [f for f in listdir(pathOrtho) if (isfile(join(pathOrtho, f)) and (f[-4:]=='.png' or f[-4:]=='.PNG')  and f[0:3] =='map'  )]
ortho2FramesCut = [[ii,i] for ii,ele in  enumerate(orthoFramesName) for i,char_ in enumerate(ele) if char_=='_' or char_=='.']   
ortho2FramesCut = [  [ortho2FramesCut[i][1]+1,ortho2FramesCut[i+1][1]+1, ortho2FramesCut[i+2][1]+1]  for i in range(0,ortho2FramesCut.__len__(),3)]
ortho2Frames =  [ [int(ele[ortho2FramesCut[i][0]:ortho2FramesCut[i][1]-1]), int(ele[ortho2FramesCut[i][1]:ortho2FramesCut[i][2]-1])] for i,ele in enumerate(orthoFramesName)]
sortInd = np.argsort([ortho2Frames_[0] for ortho2Frames_ in ortho2Frames])
orthoFrames = [{'fileName': orthoFramesName[i], 'orthoForFramesInd': ortho2Frames[i]}   for i in sortInd]
'''----------------------------------------------------------------------------'''
# pixel utm location:
with open(pathOrtho + '/location.json') as json_file:
    orthosInfo = json.load(json_file)
pixels = np.array([ele['pixel'] for ele in orthosInfo[orthoFrames[0]['fileName']]], np.float32)[0:3]
locUTM = np.array([ele['UTM'] for ele in orthosInfo[orthoFrames[0]['fileName']]], np.float32)[0:3]

# warp_mat = cv2.getAffineTransform(pixels, locUTM)
# estUTM0 = np.dot(warp_mat,np.array([pixels[0,0], pixels[0,1], 1], np.float32))                                                                                                                        
# estUTM3 = np.dot(warp_mat,np.array([pixels[3,0], pixels[3,1], 1], np.float32))                                                                                                                        

print('Example for data ', orthosInfo[orthoFrames[0]['fileName']][0])
''' '''
matchOrto = []
for i in range(0,orthoFrames.__len__()-1):
    
    ortho1 = cv2.imread(pathOrtho + orthoFrames[i]['fileName'])
    ortho2 = cv2.imread(pathOrtho + orthoFrames[i+1]['fileName'])
    ptOrtho1, ptOrtho2, inliers = regInc.lofterExtractMatchs(ortho1, ortho2, [], 0, 1, range(1,2))
    [H, inliers] = cv2.findHomography(ptOrtho1, ptOrtho2, method=cv2.RANSAC, ransacReprojThreshold=4)
    [Hinv, inliers] = cv2.findHomography(ptOrtho2, ptOrtho1, method=cv2.RANSAC, ransacReprojThreshold=4)

    matchOrto.append({'ptOrtho1': ptOrtho1,'ptOrtho2': ptOrtho2, 'Homog': H, 'Hinv': Hinv,
                      "ortho1":orthoFrames[i]['fileName'], "ortho2":orthoFrames[i+1]['fileName']})
    
    # fig, ax = plt.subplots(1,1, num=22)
    # ax.imshow(cv2.cvtColor(ortho1, cv2.COLOR_BGR2RGB))
    # targetPt = np.array([400, 150, 1], np.float32) 
    # ax.plot(targetPt[0], targetPt[1],'bo')
    
    # targetPt = H@targetPt
    # targetPt = targetPt/targetPt[2]
            
    # fig3, ax3 = plt.subplots(1,1, num=32)
    # ax3.imshow(cv2.cvtColor(ortho2, cv2.COLOR_BGR2RGB))
    # ax3.plot(targetPt[0], targetPt[1],'bo')

'''--------------------------------------------------------------------------'''

'''Pick point on ortho and display and save on running frames'''
ortho1 = cv2.imread(pathOrtho + orthoFrames[0]['fileName'])

fig, ax = plt.subplots(1,1, num=2)
ax.imshow(cv2.cvtColor(ortho1, cv2.COLOR_BGR2RGB))
targetPt = np.array([355, 150, 1], np.float32)
targetPtSource = np.copy(targetPt)
ax.plot(targetPt[0],targetPt[1],'bo')
fig.savefig(framePath + '/targetMark/' + 'ortoMark.png', dpi=400)


startInd = 0
pnpList = []
anglesList = []
for indFrame in range(startInd, videoFrames.__len__()):
    print('indFrame = ', indFrame)
    imNav = cv2.imread(pathFrames + videoFrames[indFrame])

    orthoInd = np.argwhere([between(ele['orthoForFramesInd'], indFrame)  for ele in orthoFrames])[0][0]
    orthoCurrentFrame = orthoFrames[orthoInd]['fileName']
    ortho = cv2.imread(pathOrtho + orthoCurrentFrame)

    # ptNav, ptOrtho, angle = regInc.matches2Ortho(imNavLast, anchorStatus, orthoLast, imNav, PtsOrthoLast, displacementOrtho, indFrame, -angle, ptOnSourceNavIm)

    if isfile(framePath + '/savePickle/debug' + str(indFrame) + '.p'):
        file = open(framePath + '/savePickle/debug' + str(indFrame) + '.p', 'rb')
        data = pickle.load(file)
        ptNav = data['ptNav']
        ptOrtho = data['ptOrtho']
        file.close()
    else:
        ptNav, ptOrtho, _ = regInc.lofterExtractMatchs(imNav, ortho, [], angle, 1, rescale)
    
    
    if orthoInd>0:
        for i in range(0,orthoInd):
            targetPt = matchOrto[i]['Homog']@targetPtSource
            targetPt = targetPt/targetPt[2]   
        # fig, ax = plt.subplots(1,1, num=3)
        # ax.imshow(cv2.cvtColor(ortho, cv2.COLOR_BGR2RGB))
        # ax.plot(targetPt[0],targetPt[1],'bo')

    # fig, ax = plt.subplots(1,1, num=3)
    # ax.imshow(cv2.cvtColor(ortho, cv2.COLOR_BGR2RGB))
    # ax.plot(targetPt[0],targetPt[1],'bo')
    
    [H, inliers] = cv2.findHomography(ptOrtho, ptNav, method=cv2.RANSAC, ransacReprojThreshold=4)
    Y = H@targetPt
    Y = Y/Y[2]
 
    
    figTargetPlat, ax = plt.subplots(1,1, num=23)
    ax.imshow(cv2.cvtColor(imNav, cv2.COLOR_BGR2RGB))
    # ax.plot(Y [0],Y [1],'bo')
    ax.scatter(Y [0],Y [1],  s=10, color='b')

    figTargetPlat.savefig(framePath + '/targetMark/' + videoFrames[indFrame], dpi=400)

    object_points = np.concatenate((ptOrtho, np.zeros((ptOrtho.shape[0],1))), axis=1)
    image_points = ptNav
    retval, orvec, otvec = cv2.solvePnP(object_points, image_points, 
            camera_matrix, None, None, None, False, cv2.SOLVEPNP_ITERATIVE)
    
    rot = tf.identity_matrix()
    rot[0:3,0:3] = cv2.Rodrigues(orvec)[0]
    al, be, ga = tf.euler_from_matrix(rot, 'rxyz')
    C = -rot[0:3,0:3].transpose() @ otvec
    C = [C.squeeze()[0], C.squeeze()[1], C.squeeze()[2]]
    
    if orthoInd>0:
        pt = np.array([C[0], C[1], 1], np.float32)
        for i in range(0, orthoInd):
            Cpt = matchOrto[i]['Hinv']@pt
            Cpt = Cpt/Cpt[2]
            pt = Cpt
            
        C = [Cpt[0], Cpt[1], C[2]]   
        # fig, ax = plt.subplots(1,1, num=3)
        # ax.imshow(cv2.cvtColor(ortho, cv2.COLOR_BGR2RGB))
        # ax.plot(targetPt[0],targetPt[1],'bo')
        
    pnpList.append([rot, C,  videoFrames[indFrame]])    
    anglesList.append([al, be, ga])
    
    # regInc.DebugFlag = 1
    # regInc.CorrespondenceDebug(imNav, ortho, ptNav, ptOrtho, indFrame, title1='', title2='', saveFig=True)
    # regInc.DebugFlag = 0
    # plt.close('all')
     
    mSimilarity = trans.estimate_transform("similarity", ptNav, ptOrtho)                 
    scale = (mSimilarity.inverse.params[0,0]**2+mSimilarity.inverse.params[0,1]**2)**0.5
    angle =  -mSimilarity.rotation*180/np.pi

    
    ''' --------------- Debug Use ---------------------'''
    # structDebug = {'ptNav': ptNav, 'ptOrtho': ptOrtho, 'indFrame': indFrame}
    # file = open(framePath + '/savePickle/debug' + str(indFrame) + '.p', 'wb')
    # pickle.dump(structDebug, file)
    # file.close()
        
        
    ''' --------------- preper for next frame ---------------------'''
    orthoLast = np.copy(ortho)
    PtsOrthoLast = np.copy(ptOrtho)
    imNavLast = np.copy(imNav)
    ptOnSourceNavImLast = np.copy(ptNav)


pos = [ele[1] for ele in pnpList]   
frameName = [ele[2] for ele in pnpList]   

structDebug = {'pnpList': pnpList, 'pos': pos, 'pathOrtho': pathOrtho, 'orthoFrames': orthoFrames,
               'matchOrto': matchOrto, 'anglesList': anglesList, 'frameName': frameName}
file = open(framePath + '/savePickle/kalmanMeasurments.p', 'wb')
pickle.dump(structDebug, file)
file.close()

fig2, ax2 = plt.subplots(1,1, num=202)
ax2.set_title('All Frame Pos')
ax2.plot(pos[:,0], pos[:,1], '-')
for i in range(pos.shape[0]):
    ax2.plot(pos[i,0], pos[i,1], '.')
    ax2.text(pos[i,0], pos[i,1], str(i))


ortho1 = cv2.imread(pathOrtho + orthoFrames[0]['fileName'])
fig, ax = plt.subplots(1,1, num=2)
ax.imshow(cv2.cvtColor(ortho1, cv2.COLOR_BGR2RGB))
ax.plot(pos[:,0], pos[:,1], 'bo')

fig2, ax2 = plt.subplots(1,1, num=204)
ax2.set_title('All Frame high')
ax2.plot(pos[:,2], '-')

anglesList = np.array(anglesList, np.float32)
fig2, ax2 = plt.subplots(1,1, num=202)
ax2.set_title('All Frame angles')
ax2.plot(anglesList[:,0]*180/np.pi, 'r-')
ax2.plot(anglesList[:,1]*180/np.pi, 'g-')
ax2.plot(anglesList[:,2]*180/np.pi, 'b-')




# Initialize the Kalman filter
kalman_2d = cv2.KalmanFilter(4, 2)
kalman_2d.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
kalman_2d.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
kalman_2d.processNoiseCov = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) /10000
kalman_2d.measurementNoiseCov = np.array([[10, 0], [0, 10 ]], np.float32) /10000

 
vx = np.median(pos[0:-1,0]-pos[1:,0])
vy = np.median(pos[0:-1,1]-pos[1:,1])

# Simulation parameters
initial_state = [pos[0][0], pos[0][1], vx, vy]  # Initial position and velocity

# kalman_2d.statePre = np.array([ [initial_state[0]], [initial_state[1]], [0], [0]], np.float32)
# kalman_2d.statePost = np.array( [[initial_state[0]], [initial_state[1]], [0], [0]], np.float32)

measurements = []
predictions = []
for point in list(pos):
    # Simulate noisy measurement
    measurement = point[0:2]
    measurements.append(measurement)
    
    # Kalman predict and correct steps
    prediction = kalman_2d.predict()
    predictions.append(prediction)
    kalman_2d.correct(np.array([[measurement[0]], [measurement[1]]], np.float32))

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title("Kalman Filter in 2D Motion Estimation")
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")

# Plotting the true path, noisy measurements, and Kalman filter estimations
# ax.plot(true_path[:, 0], true_path[:, 1], 'g-', label="True Path")
ax.scatter(np.array(measurements)[:, 0], np.array(measurements)[:, 1], c='red', s=20, label="Noisy Measurements")
ax.plot(np.array(predictions)[:, 0, 0], np.array(predictions)[:, 1, 0], 'b-', label="Kalman Filter Estimation")
ax.legend()
plt.show()

predictionsOrtho = np.array(predictions)[:,0:2].squeeze()
diff = np.array([np.diff(predictionsOrtho[:,0]), np.diff(predictionsOrtho[:,1])], np.float32)
ind = np.sum(diff**2, axis=0)**0.5<15
ind[0:8] = False
predictionsOrtho = predictionsOrtho[1:]
ortho1 = cv2.imread(pathOrtho + orthoFrames[0]['fileName'])
fig, ax = plt.subplots(1,1, num=42)
ax.imshow(cv2.cvtColor(ortho1, cv2.COLOR_BGR2RGB))
ax.plot(predictionsOrtho[ind,0], predictionsOrtho[ind,1], 'bo')


















def createVideo(framesPath):
    
    # ffmpeg -framerate 12 -i  %05d.png -c:v libx264 -pix_fmt yuv420p output.mp4
    print('ffmpeg')
    print('ffmpeg')
    print('ffmpeg')
    print('ffmpeg')
    print('create frames with padding then run mmpeg')
    print('ffmpeg -framerate 12 -i  %05d.png -c:v libx264 -pix_fmt yuv420p output.mp4')

    framesPath = framePath + '/targetMark/'
    ortho = cv2.imread(framesPath + 'ortoMark.png')
    videoFrames = [f for f in listdir(framesPath) if isfile(join(framesPath, f)) and f[0:4]!='orto' and f[0]=='0'  and f!='video.avi' ]
    videoFramesInd = np.argsort([int(f[0:-4]) for f in listdir(framesPath) if isfile(join(framesPath, f))  and f[0:4]!='orto' and f[0]=='0' and f!='video.avi' ])
    imNav = cv2.imread(framesPath + videoFrames[0])
    orthoVideo = cv2.resize(ortho, (imNav.shape[1], imNav.shape[0]))
    
    
    # choose codec according to format needed
    video_dim = (imNav.shape[0], imNav.shape[1])
    
    filename = framePath + '/createVideo/'
    # vidwriter = cv2.VideoWriter(framesPath+"output2.avi", 0, 1, video_dim)  
    for indFrame in videoFramesInd:
        imNav = cv2.imread(framesPath + videoFrames[indFrame])
        frameVideo = np.concatenate ((orthoVideo, imNav), axis=1)
        cv2.imwrite(filename + videoFrames[indFrame][0:-4].zfill(5) + '.png', frameVideo)
        # vidwriter.write(imNav)
        print(indFrame)



createVideo(framePath + '/pdr/')
