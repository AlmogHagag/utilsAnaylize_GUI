import numpy as np 
import cv2 
from os import listdir
from os.path import isfile, join
import pickle
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import os
'''
The script get list of images from derctory and point on every image, the script perate optical flow on consecutive frames,
the the algo averge between positions from optical flow to registration between ortho to platform image, the registration operate should run before and save result
using script name navIAI\scripts\scriptFinder.py 
'''


print('you should run scriptFider.py before to get points from ortho to capture platform image')

root = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\withMap\\movies\\minute_8_sec_9_step_1\\'
finderRegistrationResults = root + 'savePickleFinder\\'
pathFrames = root + 'frames\\'


frameNames = [f for f in listdir(pathFrames) if isfile(join(pathFrames, f))]
frameType = frameNames[0][-4:]
pFiles = [f for f in listdir(finderRegistrationResults) if isfile(join(finderRegistrationResults, f)) and f[0:6]=='finder' and f[-2:]=='.p'   ]
videoFrames = [f[7:-2] for f in listdir(finderRegistrationResults) if isfile(join(finderRegistrationResults, f)) and f[0:6]=='finder' and f[-2:]=='.p'   ]
flagDebug = 0



def bilinear_interpolate(img, x, y):
    # Perform bilinear interpolation for the flow values at non-integer coordinates
    x0 = int(np.floor(x))
    x1 = int(np.ceil(x))
    y0 = int(np.floor(y))
    y1 = int(np.ceil(y))

    if x0 == x1 and y0 == y1:
        return img[y0, x0]
    elif x0 == x1:
        return img[y0, x0] * (y1 - y) + img[y1, x0] * (y - y0)
    elif y0 == y1:
        return img[y0, x0] * (x1 - x) + img[y0, x1] * (x - x0)
    else:
        Ia = img[y0, x0]
        Ib = img[y1, x0]
        Ic = img[y0, x1]
        Id = img[y1, x1]

        wa = (x1 - x) * (y1 - y)
        wb = (x1 - x) * (y - y0)
        wc = (x - x0) * (y1 - y)
        wd = (x - x0) * (y - y0)

        return wa * Ia + wb * Ib + wc * Ic + wd * Id
    
    

'''-----------------------------------------------------------------------------'''

def optivalFlow(gray1, gray2, p0):
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 8, 15, 3, 5, 1, 0)
    # Determine the interpolated flow at the floating-point coordinate
    dx = bilinear_interpolate(flow[..., 0], p0[0], p0[1])
    dy = bilinear_interpolate(flow[..., 1], p0[0], p0[1])
    new_point = p0 + np.array([dx, dy])
    return new_point

resizeFactor = 2

# Load, Track source point p0, this point is from projection from ortho photo
# file = open(finderRegistrationResults + '/' + pFiles[5], 'rb')
# data = pickle.load(file)
# file.close() 
# print('-------------------------------------------------')
# print('ortho photo path', data['pathOrtho'])
# print('poiny on ortho = ', data['targetPt'])
# print('-------------------------------------------------')
# print('frame path', data['pathFrames'] + data['fileName'])
# print('points on current = ', data['ptOnGroundPixelCenter'])
# print('-------------------------------------------------')
# OrthoTarget = data.copy()

# ptOnGround1 = {'ptFromRegi': data['ptOnGroundPixelCenter'], 'frame': videoFrames[0], 'opFlow': []}
# p0 =  ptOnGround1['ptFromRegi'][0:2]/resizeFactor # platform target point from match

avgFinder = []
smootOverXframes = 5
for  targetPlatformImg in videoFrames[smootOverXframes:201]:

    sourceImageInd = [i for i,ele in  enumerate(videoFrames)  if ele== targetPlatformImg][0]
    frameSource = cv2.imread(pathFrames +  videoFrames[sourceImageInd] + frameType)
    frameSourceColor = cv2.resize(frameSource, (0,0), fx=1/resizeFactor, fy=1/resizeFactor)
    frameSourceGray = cv2.cvtColor(frameSourceColor, cv2.COLOR_BGR2GRAY)
    targetFrame = videoFrames[sourceImageInd]
    print('targetFrame = ', targetFrame)
    frameInd = sourceImageInd - smootOverXframes


    pt = []
    # transform point from map to 5 images, and on each one operate optical flow to the six one the avrage on all the 5 point.  
    iImage = frameInd
    while iImage< sourceImageInd:
        
        # print( videoFrames[iImage])
        frame = cv2.imread(pathFrames +  videoFrames[iImage] + frameType)
        frameColor = cv2.resize(frame, (0,0), fx=1/resizeFactor, fy=1/resizeFactor)
        frameGray = cv2.cvtColor(frameColor, cv2.COLOR_BGR2GRAY)

        file = open(finderRegistrationResults + '/' + pFiles[iImage], 'rb')
        data = pickle.load(file)
        file.close() 
        ptOnGround1 = {'ptFromRegi': data['ptOnGroundPixelCenter'], 'frame': videoFrames[iImage], 'opFlow': [] }
        p0 =  ptOnGround1['ptFromRegi'][0:2]/resizeFactor  # platform target point from match

        p1OF = optivalFlow(frameGray, frameSourceGray, p0)  # p1OF optical flow promote point to countinus platform images

        if flagDebug:
            fig, ax = plt.subplots(1,2, num=301)
            ax[0].imshow(cv2.cvtColor(frameGray, cv2.COLOR_BGR2RGB))
            ax[0].scatter(p0[0], p0[1], s=10)

            ax[1].imshow(cv2.cvtColor(frameSourceGray, cv2.COLOR_BGR2RGB))
            ax[1].scatter(p1OF[0], p1OF[1], s=10)
        
        transPtOF = {'sourcePt': data['ptOnGroundPixelCenter'], 'sourceFrame': videoFrames[iImage],
                    'targetFrame': videoFrames[sourceImageInd], 'OFpt': p1OF*resizeFactor   }
        
        pt.append(transPtOF['OFpt']) # points on target platform frame -->  videoFrames[sourceImageInd]


        print(videoFrames[iImage] +'_to_' +   videoFrames[sourceImageInd])
        file = open(finderRegistrationResults + 'transPtOF_' +  videoFrames[iImage] +'_to_' +   videoFrames[sourceImageInd] + '.p', 'wb')
        pickle.dump(transPtOF, file)
        file.close() 
        iImage = iImage + 1
        
    file = open(finderRegistrationResults + '/' + pFiles[iImage], 'rb')
    data = pickle.load(file)
    file.close() 
    # pt.append(data['ptOnGroundPixelCenter'][0:2]) # points on target platform frame -->  videoFrames[sourceImageInd]

    avgPt = np.mean(np.array(pt, np.float32), axis=0)
    avgFinder.append({'avgPt':avgPt, 'targetFrame': videoFrames[sourceImageInd]})
    if flagDebug:
        fig, ax = plt.subplots(1,1,num=6)
        ax.imshow(cv2.cvtColor(frameSource, cv2.COLOR_BGR2RGB))
        for  pt_ in  pt:
            ax.scatter(pt_[0], pt_[1], s=10)
    
    if avgFinder.__len__() % 10 == 0:
        file = open(finderRegistrationResults + 'avgFinder.p', 'wb')
        pickle.dump(avgFinder, file)
        file.close() 


if not os.path.exists(root + '\\smoothFinder\\'):
    os.mkdir(root + '\\smoothFinder\\') 
matplotlib.use('Agg')

for ele in avgFinder:
    print(ele['targetFrame'])
    I = cv2.imread(pathFrames + ele['targetFrame'] + frameType)
    fig, ax = plt.subplots(1,1,num=6)
    ax.imshow(cv2.cvtColor(I, cv2.COLOR_BGR2RGB))
    ax.scatter(ele['avgPt'][0], ele['avgPt'][1], s=10)
    fig.savefig(root + '\\smoothFinder\\' + 'smooth_' + ele['targetFrame'] + frameType )
    plt.close('all')
    
    

    



