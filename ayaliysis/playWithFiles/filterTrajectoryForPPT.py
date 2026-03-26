import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from os import listdir
from os.path import isfile, join
import pickle 
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
import pandas as pd
import utm

'''
the script is used to analyze the PNP results from the thermal navigation data set
the set is from cyberbee thermal_2025-02-20-10-31-52-126322375_479_analyzed
on the pnp results, the script will plot the trajectory and the ortho image
and gps data which given by cyberbee on csv, the problem is not sync to frames.
'''
rootSaveResultsPickle = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/slam/thermal_2025-02-20-10-31-52-126322375_479_analyzed/thermal_test_6_356/allFrames/pickleResultsTrajec/'
dataSetPath = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/slam/thermal_2025-02-20-10-31-52-126322375_479_analyzed/thermal_test_6_356/allFrames/Debug'
startImageInd = 3820   # 750, 200 # 200 # 1355 2460, 2710

# navPosFiles = [f for f in listdir(rootSaveResultsPickle) if isfile(join(rootSaveResultsPickle, f))  and f[0:6]=='navPos']
# navPosFilesData = [os.path.getmtime(rootSaveResultsPickle + f) for f in listdir(rootSaveResultsPickle) if isfile(join(rootSaveResultsPickle, f))  and f[0:6]=='navPos']
# ind = np.array(navPosFilesData).argmax()
# print('File create time ', time.ctime(navPosFilesData[ind]))


file = open(dataSetPath + '/debug' + str(startImageInd) + '.p', 'rb')
data = pickle.load(file)
pnp_List = data['nav_pnp_List']

# file = open(rootSaveResultsPickle + '/' + navPosFiles[ind], 'rb')
# navPosData  = pickle.load(file)
# file.close() 

file = open(rootSaveResultsPickle + '/ortho.p', 'rb')
ortho_  = pickle.load(file)
file.close()  

# navPosDataSlam = np.array(navPosData['lLocPixelOrtoSLAM'])
# navPosDataAnchor = np.array(navPosData['lLocPixelOrto'])
# note nav is not from the pickle file, but from the  main script, therfore need to run in debug and set the startImageInd
# navPosDataAnchorPNPCorners = np.array([pnpR['conerPtOnGround'] for pnpR in pnp_List]).reshape(-1, 3)


navPosDataAnchorPNP = np.array([pnpR['pnpPos'] for pnpR in pnp_List])  

fig, ax = plt.subplots(1,1, num=98)
ax.imshow(cv2.cvtColor(ortho_['ortho'],cv2.COLOR_BGR2RGB))
# ax.plot(navPosDataAnchor[:,1], navPosDataAnchor[:,0], 'm.')
ax.plot(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1],'r.')


fig, ax = plt.subplots(1,1, num=15)
ax.plot(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1],'r.')
ax.set_title('PNP Trajectory')


# Apply a simple moving average filter to smooth the trajectory
window_size = 30  # You can adjust the window size for more/less smoothing
if len(navPosDataAnchorPNP) >= window_size:
    kernel = np.ones((window_size, 1)) / window_size
    navPosDataAnchorPNP_smooth = np.vstack([
        np.convolve(navPosDataAnchorPNP[:, 0], kernel.ravel(), mode='valid'),
        np.convolve(navPosDataAnchorPNP[:, 1], kernel.ravel(), mode='valid'),
        np.convolve(navPosDataAnchorPNP[:, 2], kernel.ravel(), mode='valid')
    ]).T
    # Plot the smoothed trajectory
    fig, ax = plt.subplots(1,1, num=16)
    ax.plot(navPosDataAnchorPNP_smooth[:,0], navPosDataAnchorPNP_smooth[:,1], 'b-', label='Smoothed')
    ax.plot(navPosDataAnchorPNP[:,0], navPosDataAnchorPNP[:,1], 'r-', alpha=0.3, label='Original')
    ax.set_title('Smoothed PNP Trajectory')
    ax.legend()
else:
    print("Not enough points to smooth with window size", window_size)


# Resize ortho_['ortho'] by a factor of 10
scale_factor = 10
ortho_resized = cv2.resize(ortho_['ortho'], (ortho_['ortho'].shape[1] // scale_factor, ortho_['ortho'].shape[0] // scale_factor),
                            interpolation=cv2.INTER_NEAREST)


fig, ax = plt.subplots(1,1, num=91)
ax.imshow(cv2.cvtColor(ortho_resized,cv2.COLOR_BGR2RGB))
ax.plot(navPosDataAnchorPNP_smooth[:-70,0]/scale_factor, navPosDataAnchorPNP_smooth[:-70,1]/scale_factor,'r.')


# save_dir = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/slam/thermal_2025-02-20-10-31-52-126322375_479_analyzed/thermal_test_6_356/allFrames/forVideo/'
# os.makedirs(save_dir, exist_ok=True)
# fig, ax = plt.subplots(1,1, num=90)
# for i in range(0, len(navPosDataAnchorPNP_smooth), 1): # len(navPosDataAnchorPNP_smooth)
#     ax.imshow(cv2.cvtColor(ortho_resized,cv2.COLOR_BGR2RGB)[0:700,100:,:])
#     ax.plot(navPosDataAnchorPNP_smooth[0:i, 0] / scale_factor - 100.0, navPosDataAnchorPNP_smooth[0:i, 1] / scale_factor, 'b.')
#     save_path = os.path.join(save_dir, f'{i:05d}.png')
#     ax.axis('off')
#     plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
#     ax.cla()
#     print(f'Saved frame {i} to {save_path}')
#     # ax.axis('off')
#     # plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
#     # ax.cla()
#     # a
# plt.close('all')

# Plot the 3D trajectory of the smoothed PNP data
fig = plt.figure(num=99)
ax = fig.add_subplot(111, projection='3d')
ax.plot(navPosDataAnchorPNP_smooth[:-70, 0], navPosDataAnchorPNP_smooth[:-70, 1], -navPosDataAnchorPNP_smooth[:-70, 2], 'b-')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Smoothed PNP Trajectory (3D)')
plt.show()



rootCSV = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/slam/thermal_2025-02-20-10-31-51-927740750_419/'
CSVFiles = [f for f in listdir(rootCSV) if isfile(join(rootCSV, f))  and f[-3:]=='csv' and f[0:3]=='gps']


csv_path = os.path.join(rootCSV, CSVFiles[0])
df_np = pd.read_csv(csv_path).to_numpy()

fig, ax = plt.subplots(1,1, num=101)
ax.plot(df_np[:,1], df_np[:,2], 'g-', label='CSV Trajectory')

plt.close('all')


rootGPS = 'C:/Users/850503/OneDrive - Israel Aerospace Industries/Documents/Almog/data/nav/slam/thermal_2025-02-20-10-31-51-927740750_419/'

gpsFile ='imx8_gps.csv'
gpsFile = os.path.join(rootGPS, gpsFile)
gpsData = pd.read_csv(gpsFile).to_numpy()

# Convert GPS lat/lon to UTM coordinates
gps_lat = gpsData[:, 1]
gps_lon = gpsData[:, 2]
utm_coords = np.array([utm.from_latlon(lat, lon)[:2] for lat, lon in zip(gps_lat, gps_lon)])
utm_x = utm_coords[:, 0]
utm_y = utm_coords[:, 1]


rootPath = 'C:/Users/850503/Documents/Almog/navigation/navIAI/'
import sys
sys.path.append(rootPath)
from jsonList.code.selectJson import getJson
import pathlib
filePath = pathlib.Path(__file__).parent.resolve()
setUpNav = getJson(filePath)       
anchorStatus = setUpNav['anchorStatus']

ROIsizePixels = [key_ for key_ in list(setUpNav.keys()) if key_=='ROIsizePixels']
ROIsizePixels = setUpNav['ROIsizePixels']

# Main path
# rootPath = 'C:/Users/oper/Documents/Nav/'
rootPath = setUpNav['rootPath'] 
framePath = dataSetPath  +  setUpNav["framePath"]     # Frame path
orthoPath = rootPath  +  setUpNav['orthoPath']        # Orto, DTM Path 
rootDTM =  rootPath   +  setUpNav["rootDTM"]  

from mapUtils.TFWread import mapInfrastructure

mapIntra = mapInfrastructure(orthoPath, framePath, rootDTM, setUpNav)  # init class
mapIntra.initInfrastructure()
NeterLocation = setUpNav["GEOlocation"]
localMapInc = mapIntra.returnTFWcloseTOaimLocation(NeterLocation, setUpNav['ROIsizePixels'])

pixelDTM = localMapInc.geoDTM2pixel(utm_coords) # 34, 32  # geo -> pixel

fig, ax = plt.subplots(1, 1, num=22)
ax.imshow(cv2.cvtColor(localMapInc.ortho, cv2.COLOR_BGR2RGB))
ax.set_title('localMapInc.ortho')
ax.plot(pixelDTM[0, 0], pixelDTM[0, 1], 'b.', label='pixelDTM Trajectory')
ax.plot(navPosDataAnchorPNP_smooth[0,0], navPosDataAnchorPNP_smooth[0,1],'r.')


lg = np.array([70, 20])
pixelDTM = pixelDTM + lg
fig, ax = plt.subplots(1, 1, num=102)
ax.imshow(cv2.cvtColor(localMapInc.ortho[0:3000, 0:3000,:], cv2.COLOR_BGR2RGB))
ax.set_title('ortho, optical nav red, GPS blue')
ax.plot(pixelDTM[0:10, 0], pixelDTM[0:10, 1], 'b.')



fig, ax = plt.subplots(1, 1, num=102)
ax.imshow(cv2.cvtColor(localMapInc.ortho, cv2.COLOR_BGR2RGB))
ax.set_title('ortho, optical nav red, GPS blue')
ind = pixelDTM[:, 1]<navPosDataAnchorPNP_smooth[-80,1]
ax.plot(pixelDTM[ind, 0], pixelDTM[ind, 1], 'b-')
ax.plot(navPosDataAnchorPNP_smooth[:-80,0], navPosDataAnchorPNP_smooth[:-80,1],'r.')

index = []
dis = []
sizeVec = 200
for i in range(0, len(navPosDataAnchorPNP_smooth[:-sizeVec]), 1):
    l = np.sum( (navPosDataAnchorPNP_smooth[i,0:2] - pixelDTM[ind])**2, axis=1 )**0.5
    index.append(l.argmin())
    dis.append(navPosDataAnchorPNP_smooth[i,0:2] - pixelDTM[ind][index[-1], :])
    
dis = np.array(dis)
fig, ax = plt.subplots(1, 1, num=103)
ax.hist(dis[:,1], bins=100)
fig, ax = plt.subplots(1, 1, num=102)
ax.hist(dis[:,0], bins=100)

fig, ax = plt.subplots(1, 1, num=112)
ax.hist(dis[:,0]/10, bins=100)
ax.set_title('histogram error in meters')
ax.set_ylabel('Error')

dis = navPosDataAnchorPNP_smooth[:-sizeVec,0:2] - pixelDTM[ind][index, :]
fig, ax = plt.subplots(1, 1, num=103)
ax.hist(np.sum(dis**2, axis=1)**0.5, bins=100)
    
    
    

