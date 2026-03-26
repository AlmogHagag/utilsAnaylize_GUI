import numpy as np 
import cv2 
from os import listdir
from os.path import isfile, join
import pickle
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

'''
The script get list of images from dirctory and point on every image, the script operate optical flow on consecutive frames,
the the algo averge between positions from optical flow to registration between ortho to platform image, the registration operate 
should run before and save result using script name navIAI\scripts\scriptFinder.py 
'''

print('please, run scriptFider.py before to get points from ortho to capture platform image')

root = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\withMap\\movies\\minute_8_sec_9_step_1\\'
finderRegistrationResults = root + 'savePickleFinder\\'
pathFrames = root + 'frames\\'

pFiles = [f for f in listdir(finderRegistrationResults) if isfile(join(finderRegistrationResults, f)) and f[-2:]=='.p'   ]
videoFrames = [f[7:-2] for f in listdir(finderRegistrationResults) if isfile(join(finderRegistrationResults, f)) and f[-2:]=='.p'   ]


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
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.8, 4, 15, 3, 5, 1, 0)
    # Determine the interpolated flow at the floating-point coordinate
    dx = bilinear_interpolate(flow[..., 0], p0[0], p0[1])
    dy = bilinear_interpolate(flow[..., 1], p0[0], p0[1])
    new_point = p0 + np.array([dx, dy])
    return new_point


file = open(finderRegistrationResults + '/' + pFiles[0], 'rb')
data = pickle.load(file)
file.close() 
ptOnGround1 = {'ptFromRegi': data['ptOnGroundPixelCenter'], 'frame': videoFrames[0], 'opFlow': [] }


frame1 = cv2.imread( pathFrames + videoFrames[0] + '.png')
frame1 = cv2.resize(frame1, (0,0), fx=0.5, fy=0.5)
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)


# Detect corners in the first frame
p0 =  ptOnGround1['ptFromRegi'][0:2]/2


frameInd = 1
while frameInd<videoFrames.__len__(): 
    
    print( videoFrames[frameInd])
    frame2 = cv2.imread(pathFrames +  videoFrames[frameInd] + '.png')
    frame2 = cv2.resize(frame2, (0,0), fx=0.5, fy=0.5)
    frame_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    
    p1 = optivalFlow(gray1, frame_gray, p0)

    fig, ax = plt.subplots(1,2, num=301)
    ax[0].imshow(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
    ax[0].scatter(p0[0], p0[1], s=10)

    ax[1].imshow(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))
    ax[1].scatter(p1[0], p1[1], s=10)
    
    
    '''-----------------------------------------------------------------------------'''
    file = open(finderRegistrationResults + '/' + pFiles[frameInd], 'rb')
    data = pickle.load(file)
    file.close() 
    ptOnGround1 = {'ptFromRegi': data['ptOnGroundPixelCenter'], 'frame': videoFrames[frameInd], 'opFlow': [] }
    p0 =  ptOnGround1['ptFromRegi'][0:2]/2
    '''-----------------------------------------------------------------------------'''

    # Updating Previous frame and points  
    gray1 = frame_gray.copy()
    frame1 = frame2.copy() 
    frameInd = frameInd + 1






# Parameters for Shi-Tomasi corner detection
feature_params = dict(maxCorners=100,
                      qualityLevel=0.3,
                      minDistance=7,
                      blockSize=7)

# Parameters for Lucas-Kanade optical flow
lk_params = dict(winSize=(15, 15),
                 maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# Detect corners in the first frame
p0 = cv2.goodFeaturesToTrack(gray1, mask=None, **feature_params)[0:1,:,:]
p0 =  np.expand_dims(np.expand_dims(ptOnGround1['ptFromRegi'][0:2], axis=0), axis=0).astype(np.float32)
frameInd = 1
while frameInd<videoFrames.__len__(): 
    
    print( videoFrames[frameInd])
    frame2 = cv2.imread(pathFrames +  videoFrames[frameInd] + '.png')
    frame2 = cv2.resize(frame2, (0,0), fx=0.5, fy=0.5)
    frame_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    
    # Calculate optical flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, frame_gray, p0, None, **lk_params)
    
    # Select good points
    good_new = p1[st == 1]
    good_old = p0[st == 1]


    # Create a mask image for drawing
    mask = np.zeros_like(frame1)

    # Draw the tracks
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel().astype(np.int32)
        c, d = old.ravel().astype(np.int32)
        mask = cv2.line(mask, (a, b), (c, d), (0, 255, 0), 2)
        frame2 = cv2.circle(frame2, (a, b), 5, (0, 255, 0), -1)

    img = cv2.add(frame2, mask)
    cv2.imshow('frame', img) 
    
    k = cv2.waitKey(25) 
    if k == 27: 
        break

    frameInd = frameInd + 1
    
     # Updating Previous frame and points  
    gray1 = frame_gray.copy() 
    p0 = good_new.reshape(-1, 1, 2) 
    
    
# Display the result
cv2.imshow('Optical Flow - Lucas-Kanade', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
'''
    # p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None, **lk_params)
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.8, 4, 15, 3, 5, 1, 0)

    p0 = ptOnGround1['ptFromRegi']
    pt0Round = np.round(p0).astype(np.int32)
    U = p0[0] + flow[pt0Round[0], pt0Round[1], 0]
    V = p0[1] + flow[pt0Round[0], pt0Round[1], 1]
    
    fig, ax = plt.subplots(1,2, num=301)
    ax[0].imshow(frame1)
    ax[0].scatter(p0[0], p0[1], s=10)

    ax[1].imshow(frame2)
    ax[1].scatter(U, V, s=10)


    gray1 = gray2
    frame1 = frame2
    
'''
    # file = open(finderRegistrationResults + '/' + pFiles[frameInd], 'rb')
    # data = pickle.load(file)
    # file.close()  
    # ptOnGround1 = {'ptFromRegi': data['ptOnGroundPixelCenter'], 'frame': videoFrames[frameInd], 'opFlow': [] }
    
    
    # frameInd = frameInd + 1    
    # frame2 = cv2.imread(pathFrames +  videoFrames[frameInd] + '.png')
    # gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
