import os
print(os.getcwd())
os.chdir("..")
import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
rootPath = 'C:/Users/850503/Documents/Almog/navigation/'
import sys
sys.path.insert(1, rootPath + '/LoFTR-master/LoFTR-master/')
sys.path.insert(1, rootPath + '/navIAI/')

from cvUtils.integrationWithSLAM import SlamAnchor
import pathlib
import json
from mapUtils.TFWread import mapInfrastructure

rootJson = './../../../json/setUpNav.json'
filePath = pathlib.Path(__file__).parent.resolve()

# Convert JSON String to Python
with open(filePath._str + rootJson) as json_file:
    setUpNav = json.load(json_file)
       
       
OPTIMIZATION = setUpNav['OPTIMIZATION']
height = setUpNav['height']
method = setUpNav['method']   #'Homography'  #'Homography' OPTIMIZATION
angleGimbalY = setUpNav['angleGimbalY']
anchorStep = setUpNav['anchorStep']
anchorStatus = setUpNav['anchorStatus']
saveModule = setUpNav['saveModule']
ROIsizePixels = [key_ for key_ in list(setUpNav.keys()) if key_=='ROIsizePixels']
if ROIsizePixels:
    ROIsizePixels = setUpNav['ROIsizePixels']
else:
    ROIsizePixels = 250
    
rootPath = setUpNav['rootPath']   
orthoPath = rootPath  +  setUpNav['orthoPath'] 
dataSetPath = rootPath  +  setUpNav['dataSetPath'] 
rootDTM =  rootPath   +  setUpNav["rootDTM"]  

# Frame path
framePath = dataSetPath  +  setUpNav["framePath"]  

mapIntra = mapInfrastructure(orthoPath, framePath, rootDTM)

# Main path
# rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = setUpNav['rootPath']   
dataSetPath = rootPath  +  setUpNav['dataSetPath'] 
# Frame path
framePath = dataSetPath  +  setUpNav["framePath"]  
# SLAM path
slamDataPath = dataSetPath + setUpNav['slamDataPath'] 
operateSlam = True  # True, False
NeterLocation = [32.267226, 34.847624] # GeoLocForSelectingOrtho

localMapInc = mapIntra.returnTFWcloseTOaimLocation(NeterLocation, setUpNav['ROIsizePixels'])
debugPathHorn = dataSetPath + '/Debug/'

integrationSlam = SlamAnchor(operateSlam, localMapInc, debugPathHorn)

slamData, posMap = integrationSlam.uploadDataFromFiles(slamDataPath, dataSetPath)

frames = [num for num in list(posMap.keys())]

rootFrames = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/frames/'
rootSave = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/results/flip2/' 


fig, ax = plt.subplots(1,3, num=981)
rootTraj = 'C:/Users/850503/Documents/Almog/navigation/magicBox/test set-MB1/Navigation and pixel/Nav and Pixel test set 11.10.2017 1.2/del/'
listErrorX = []
listErrorY = []

for imInd in range(0,3550,1): #range(0,100,10):
        fig, ax = plt.subplots(num=981,nrows=1, ncols=3, figsize=(17, 8))
        ax[0].set_title('Ortho-Photo', fontsize=10)
        ax[1].set_title('Platform', fontsize=10)
        ax[2].set_title('Position Error', fontsize=10)
        traj = cv2.imread(rootSave + '/image_' + str(imInd).zfill(4) + '.png')
        ax[0].imshow(cv2.cvtColor(cv2.flip(traj, 0), cv2.COLOR_BGR2RGB))
        ax[0].axis('off')

        
        I = cv2.imread(rootFrames + frames[imInd] + '.PNG')
        ax[1].imshow(cv2.cvtColor(I, cv2.COLOR_BGR2RGB))
        ax[1].axis('off')

        listErrorX.append(np.random.randn(1))
        listErrorY.append(np.random.randn(1))
        ax[2].plot(listErrorY, '-.')
        
        plt.tight_layout()
             
        ax[0].set_position([-0.25,0.25, 1, 0.7])
        ax[1].set_position([0.25, 0.4, 1, 0.5])
        ax[2].set_position([0.25, 0.04, 0.5, 0.2])
        fig.savefig(rootTraj + '/' + str(imInd).zfill(5) + '.png',  dpi=500)
        
        plt.close('all')