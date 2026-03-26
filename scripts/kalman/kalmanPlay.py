import cv2
import numpy as np
import matplotlib
import pickle 
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
from os import listdir
from os.path import isfile, join
os.chdir("..")

print('try https://github.com/ido90/Optimized-Kalman-Filter')
root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/movies/'
framePath = root + '/minute_9_sec_2_step_1_ayalize/'


file = open(framePath + '/savePickle/kalmanMeasurments.p', 'rb')
data = pickle.load(file)
pnpList = data['pnpList']
pos = data['pos']
pathOrtho = data['pathOrtho']
orthoFrames = data['orthoFrames']
pathOrtho = framePath + '/ortho/'
# orthoFrames = ([{'fileName':f} for f in listdir(pathOrtho) if isfile(join(pathOrtho, f) ) and f[0:3]=='map'])

matchOrto = data['matchOrto']
frameName = data['frameName']
# pathFrames = data['pathFrames']
file.close()


pos = np.array([ele[1] for ele in pnpList], np.float32).squeeze()
diff = np.array([np.diff(pos[:,0]), np.diff(pos[:,1])], np.float32)
ind = np.sum(diff**2, axis=0)**0.5<10
pos = pos[1:]
# pos = pos[ind,:]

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

# anglesList = np.array(anglesList, np.float32)
# fig2, ax2 = plt.subplots(1,1, num=202)
# ax2.set_title('All Frame angles')
# ax2.plot(anglesList[:,0]*180/np.pi, 'r-')
# ax2.plot(anglesList[:,1]*180/np.pi, 'g-')
# ax2.plot(anglesList[:,2]*180/np.pi, 'b-')




# Initialize the Kalman filter
kalman_2d = cv2.KalmanFilter(4, 2)
kalman_2d.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
kalman_2d.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
kalman_2d.processNoiseCov = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) /10000
kalman_2d.measurementNoiseCov = np.array([[10, 0], [0, 10 ]], np.float32) /10

 
vx = np.median(pos[0:-1,0]-pos[1:,0])
vy = np.median(pos[0:-1,1]-pos[1:,1])

# Simulation parameters.
initial_state = [pos[0][0], pos[0][1], vx, vy]  # Initial position and velocity

# kalman_2d.statePre = np.array([ [initial_state[0]], [initial_state[1]], [0], [0]], np.float32)
# kalman_2d.statePost = np.array( [[initial_state[0]], [initial_state[1]], [0], [0]], np.float32)
frameNameFilter =[]
measurements = []
predictions = []
for i in range(20, ind.shape[0]):
    point = list(pos)[i]
    # Simulate noisy measurement
    measurement = point[0:2]
    measurements.append(measurement)
    
    # Kalman predict and correct steps
    prediction = kalman_2d.predict()
    predictions.append(prediction)
    frameNameFilter.append(frameName[i])
    if ind[i]:
        kalman_2d.correct(np.array([[measurement[0]], [measurement[1]]], np.float32))

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title("Kalman Filter in 2D Motion Estimation")
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.scatter(np.array(measurements)[:, 0], np.array(measurements)[:, 1], c='red', s=20, label="Noisy Measurements")
# ax.plot(np.array(predictions)[:, 0, 0], np.array(predictions)[:, 1, 0], 'b-', label="Kalman Filter Estimation")
ax.plot(np.array(predictions)[:, 0, 0], np.array(predictions)[:, 1, 0], 'bo', label="Kalman Filter Estimation")

ax.legend()
plt.show()

predictionsOrtho = np.array(predictions)[:,0:2].squeeze()
diff = np.array([np.diff(predictionsOrtho[:,0]), np.diff(predictionsOrtho[:,1])], np.float32)
ind = np.sum(diff**2, axis=0)**0.5<10
ind[0:20] = False
predictionsOrtho = predictionsOrtho[1:]
ortho1 = cv2.imread(pathOrtho + orthoFrames[0]['fileName'])
fig, ax = plt.subplots(1,1, num=42)
ax.imshow(cv2.cvtColor(ortho1, cv2.COLOR_BGR2RGB))
ax.plot(predictionsOrtho[ind,0], predictionsOrtho[ind,1], 'bo')


ptOrtho3List = []

for pt in predictionsOrtho:
    pt = np.array([pt[0], pt[1], 1], np.float32)
    ptOrtho2 = matchOrto[0]['Homog'] @ pt
    ptOrtho2 = ptOrtho2/ptOrtho2[2]
    ptOrtho3 = matchOrto[1]['Homog'] @ ptOrtho2
    ptOrtho3 = ptOrtho3/ptOrtho3[2]
    ptOrtho4 = matchOrto[2]['Homog'] @ ptOrtho3
    ptOrtho4 = ptOrtho4/ptOrtho4[2]
    
    ptOrtho3List.append(ptOrtho4)
    
ptOrtho3List = np.array(ptOrtho3List)
ortho3 = cv2.imread(pathOrtho + orthoFrames[3]['fileName'])






fig, ax = plt.subplots(1,1, num=422)
ax.imshow(cv2.cvtColor(ortho3, cv2.COLOR_BGR2RGB))
ax.plot(ptOrtho3List[ind,0], ptOrtho3List[ind,1], 'bo')


if not os.path.exists(framePath + '/finalNavVideo/'):
     os.mkdir(framePath + '/finalNavVideo/')
    
pathFrames = framePath + '/finalNavVideo/'
plt.close('all')


root = 'C:/Users/850503/Documents/Almog/data/nav/save/withMap/movies/'
framePath = root + '/minute_9_sec_2_step_1_ayalize/'
startInd = 41+25
lastTrue = startInd
for i in range(startInd+1,ind.shape[0]):
    
        imNav = cv2.imread(framePath + 'frames/' +frameNameFilter[i])
        fig, ax = plt.subplots(1,2, num=421)
        ax[0].set_title('Google Maps')
        ax[0].imshow(cv2.cvtColor(ortho3, cv2.COLOR_BGR2RGB))
        if not ind[i]:
            indexs = np.argwhere(ind[startInd:lastTrue]).squeeze()+startInd
        else:
            indexs = np.argwhere(ind[startInd:i]).squeeze()+startInd
        ax[0].plot(ptOrtho3List[indexs,0], ptOrtho3List[indexs,1], 'bo')
            
        ax[1].imshow(cv2.cvtColor(imNav, cv2.COLOR_BGR2RGB))
        ax[1].set_title('Hezbollah Drone')
        fileName = str(int(frameNameFilter[i][0:-4])-startInd+1-23)
        fig.savefig(framePath + '/finalNavVideo/' + fileName.zfill(5) + '.png', dpi=400)
        plt.close('all')
        if ind[i]:
            lastTrue = i