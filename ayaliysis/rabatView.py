import numpy as np
import matplotlib
import numpy.matlib
import matplotlib.pyplot as plt


sensorSize = np.array([640, 512], np.float64)
hRabat = 100
camAngleX = 15
camAngleY = 24.0
dFovPixel = 3/sensorSize[1]
dtExposure = 15/1000
vRabat = np.array([0, 0, 200], np.float32)
FovCam = 3    # diagnal

pixelSize = 20/10**(6)
sensorSizeMeter = sensorSize*pixelSize
diagSensorSizeMeter = (sensorSizeMeter[0]**2 + sensorSizeMeter[1]**2)**0.5 
focalLength =  diagSensorSizeMeter /np.tan(np.deg2rad(FovCam/2))

# Sensor coordinate before gimbal move t < 0
fourPtSensorMeter = np.array( [[sensorSizeMeter[0],sensorSizeMeter[0] , focalLength],  
                    [-sensorSizeMeter[0],sensorSizeMeter[0] , focalLength],
                    [sensorSizeMeter[0],-sensorSizeMeter[0] , focalLength],
                    [-sensorSizeMeter[0],-sensorSizeMeter[0] , focalLength]], np.float64).T  

ptCenterSensor = np.array([0, 0, focalLength], np.float64)

# t = 0
rotX = np.array([[1, 0, 0], 
                [0, np.cos(np.deg2rad(camAngleX)),   np.sin(np.deg2rad(camAngleX))],
                [0, -np.sin(np.deg2rad(camAngleX)),   np.cos(np.deg2rad(camAngleX))]], np.float64)


rotY = np.array([[np.cos(np.deg2rad(camAngleY)), 0,  np.sin(np.deg2rad(camAngleY))],
                 [0,1,0],
                [-np.sin(np.deg2rad(camAngleY)),  0, np.cos(np.deg2rad(camAngleY))]], np.float64)


fourPtSensorMeter_0 = rotY @ rotX @ fourPtSensorMeter # Sensor coordinate after gimbal move t = 0
ptCenterSensor_0 = rotY @ rotX @ ptCenterSensor

# Assume ground is plane, plane equation y-hRabat = 0, y-100 = 0
# Calucate intersect between sensor vector to ground
lamdaSensor4Pt = hRabat/fourPtSensorMeter_0[1,:]
lamdaSensorCenterPt = hRabat/ptCenterSensor_0[1]

ptOnGround = []
for i in range(4):
    ptOnGround.append(lamdaSensor4Pt[i]*fourPtSensorMeter_0[:,i])
sensorPtOnGround = np.array(ptOnGround, np.float64)

GroundPtCenterSensor_0 = lamdaSensorCenterPt*ptCenterSensor_0

# Gimbal Correction, matrix Represntation
dzRabat = vRabat[2]*dtExposure

zx2 = hRabat/np.tan(np.deg2rad(camAngleX-FovCam/2))
zx1 = hRabat/np.tan(np.deg2rad(camAngleX+FovCam/2)) 
zxCenterSensor = hRabat/np.tan(np.deg2rad(camAngleX))
dz = zx2 - zx1

dzPixelMotionBlur = dzRabat + dz/sensorSize[1]

# Gimbal Correction.
# camAngle_dt = 180*np.arctan(hRabat/(zxCenterSensor-dzRabat))/np.pi
# gimbalCorrection = -camAngleX + camAngle_dt

def gimbalCorrection(GroundPtCenterSensor_0, vRabat, dtExposure, ptCenterSensor):
#------------------------------------------------------------------
# constrain on angle gimbal for gimbal correction.
    camCorrGimbalX_dtExp = np.rad2deg(np.arctan(GroundPtCenterSensor_0[0]/(GroundPtCenterSensor_0[2]-vRabat[2]*dtExposure)))
    camCorrGimbalZ_dtExp = np.rad2deg(np.arctan(hRabat*np.sin(np.deg2rad(camCorrGimbalX_dtExp))/GroundPtCenterSensor_0[0]))
    LAM = hRabat/ (ptCenterSensor[2]*np.sin(np.deg2rad(camCorrGimbalZ_dtExp)))
    return camCorrGimbalX_dtExp, camCorrGimbalZ_dtExp, LAM



camCorrGimbalX_dtExp, camCorrGimbalZ_dtExp , LAM=  gimbalCorrection(GroundPtCenterSensor_0, vRabat, dtExposure, ptCenterSensor)

# t = dtExposere time.
rotX = np.array([[1, 0, 0], 
                [0, np.cos(np.deg2rad(camCorrGimbalZ_dtExp)),   np.sin(np.deg2rad(camCorrGimbalZ_dtExp))],
                [0, -np.sin(np.deg2rad(camCorrGimbalZ_dtExp)),   np.cos(np.deg2rad(camCorrGimbalZ_dtExp))]], np.float64)

rotY = np.array([[np.cos(np.deg2rad(camCorrGimbalX_dtExp)), 0,  np.sin(np.deg2rad(camCorrGimbalX_dtExp))],
                 [0,1,0],
                [-np.sin(np.deg2rad(camCorrGimbalX_dtExp)),  0, np.cos(np.deg2rad(camCorrGimbalX_dtExp))]], np.float64)

ptCenterSensor_dtExpos =  rotY @ rotX @ ptCenterSensor *LAM + vRabat*dtExposure

delta = vRabat * dtExposure
ptSensorGround_dtExpos =  rotY @ rotX @ fourPtSensorMeter *LAM + np.matlib.repmat(delta,4,1).T

print('center sensor on ground after gimbal coorection = ',ptCenterSensor_dtExpos)
print('center sensor on ground before gimbal coorection = ',GroundPtCenterSensor_0)
normError = ptCenterSensor_dtExpos -GroundPtCenterSensor_0
print('Norm error on ground after gimbal correction = ', np.linalg.norm(normError))


#------------------------------------------------------------------
# Test where x1 after Gimbal Correction.
camAngle_dtExposure = camCorrGimbalZ_dtExp
zx1GimbalCorrection = hRabat/np.tan(np.deg2rad(camAngle_dtExposure+FovCam/2)) + dzRabat
zx2GimbalCorrection = hRabat/np.tan(np.deg2rad(camAngle_dtExposure-FovCam/2)) + dzRabat
zxGimbalCorrectionCenterSensor = hRabat/np.tan(np.deg2rad(camAngle_dtExposure)) + dzRabat
blurLowSensor = zx1-zx1GimbalCorrection
blurHighSensor = zx2-zx2GimbalCorrection

print('blur on z axis = [far range ',blurHighSensor, ' ,close range ', blurLowSensor,' ]')


ax = plt.figure().add_subplot(projection='3d')
for i in range(10):
    ax.scatter(0, 0, i, c='r')
ax.set_xlabel('x')  
ax.set_ylabel('y')
ax.set_zlabel('z')  
# ax.scatter(sensorPtOnGround[:,0], sensorPtOnGround[:,1], sensorPtOnGround[:,2], c='b')
    
fig2d, ax2d = plt.subplots(1, 1, num=54)
    
sensorPtOnGroundOrder = np.array([sensorPtOnGround[0,:], sensorPtOnGround[1,:], sensorPtOnGround[3,:], sensorPtOnGround[2,:],
                                  sensorPtOnGround[0,:]])

# ax.plot(sensorPtOnGroundOrder[:,0], sensorPtOnGroundOrder[:,1], sensorPtOnGroundOrder[:,2], c='b')
# ax.plot(sensorPtOnGroundOrder[0:2,0], sensorPtOnGroundOrder[0:2,1], sensorPtOnGroundOrder[0:2,2], c='b')
np.sum((sensorPtOnGroundOrder[0,:]-sensorPtOnGroundOrder[1,:])**2)**0.5
np.sum((sensorPtOnGroundOrder[2,:]-sensorPtOnGroundOrder[1,:])**2)**0.5

#-------------------------------------------------------------------------------------------#
iterNum = 30
stepAngleAl = 1/iterNum 
stepAngleAz = 25/iterNum
ptGround = []
area = []
areaRes = []
allPt = []
GroundPtCenterSensorList = []
camCorrGimbalZ_dtExp = 15
camCorrGimbalX_dtExp = 24.7

# iter time (dt) is 0.3 ms
for iter in range(30):

    camAngleX = camCorrGimbalZ_dtExp # elevation
    rotX = np.array([[1, 0, 0], 
                    [0, np.cos(np.deg2rad(camAngleX)),   np.sin(np.deg2rad(camAngleX))],
                    [0, -np.sin(np.deg2rad(camAngleX)),   np.cos(np.deg2rad(camAngleX))]], np.float64)

    camAngleY = camCorrGimbalX_dtExp  # Azimuth 
    rotY = np.array([[np.cos(np.deg2rad(camAngleY)), 0,  np.sin(np.deg2rad(camAngleY))],
                    [0,1,0],
                    [-np.sin(np.deg2rad(camAngleY)),  0, np.cos(np.deg2rad(camAngleY))]], np.float64)


    delta = vRabat*dtExposure*iter
    ptSensorGround_dtExpos_ =  rotY @ rotX @ fourPtSensorMeter  
    ptSensorGround_dtExpos = hRabat*ptSensorGround_dtExpos_/ptSensorGround_dtExpos_[1,:] + + np.matlib.repmat(delta,4,1).T
    ptSensorGround_dtExpos = ptSensorGround_dtExpos.T
    sensorPtOnGroundOrder = np.array([ptSensorGround_dtExpos[0,:], ptSensorGround_dtExpos[1,:], ptSensorGround_dtExpos[3,:], ptSensorGround_dtExpos[2,:],
                                  ptSensorGround_dtExpos[0,:]])
    
    ptCenterSensor_0 = rotY @ rotX @ ptCenterSensor
    GroundPtCenterSensor_0 = hRabat*ptCenterSensor_0/ptCenterSensor_0[1]
    GroundPtCenterSensorList.append(GroundPtCenterSensor_0)

    aa = np.sum((sensorPtOnGroundOrder[0,:]-sensorPtOnGroundOrder[1,:])**2)**0.5 # length retangle
    bb = np.sum((sensorPtOnGroundOrder[2,:]-sensorPtOnGroundOrder[1,:])**2)**0.5 # length retangle
    area.append(aa*bb)
    areaRes.append( (aa*bb)/(sensorSize[0]*sensorSize[1]))                       # resolution m per pixel

    intersect = np.sum((sensorPtOnGroundOrder[0,:]-sensorPtOnGroundOrder[1,:])**2)**0.5*0.7

    camCorrGimbalX_dtExp = np.arctan((GroundPtCenterSensor_0[0]-intersect)/(GroundPtCenterSensor_0[2] + (delta[2] +5) - delta[2]))
    camCorrGimbalX_dtExp = np.rad2deg(camCorrGimbalX_dtExp)
    camCorrGimbalZ_dtExp = np.arctan(100*np.sin(np.deg2rad(camCorrGimbalX_dtExp))/(GroundPtCenterSensor_0[0]-intersect))
    camCorrGimbalZ_dtExp = np.rad2deg(camCorrGimbalZ_dtExp)

    if np.mod(iter,2):
        ax.plot(sensorPtOnGroundOrder[:,0], sensorPtOnGroundOrder[:,1], sensorPtOnGroundOrder[:,2], c='b')
        ax2d.plot(sensorPtOnGroundOrder[:,0], sensorPtOnGroundOrder[:,2], 'm.-')
        ax2d.plot(sensorPtOnGroundOrder[:,0], sensorPtOnGroundOrder[:,2], c='b')
        if np.mod(iter,5)==0:
            ax2d.text(sensorPtOnGroundOrder[2,0], sensorPtOnGroundOrder[2,2], str(int(blurHighSensor*100)/100), color='b')
            ax2d.text(sensorPtOnGroundOrder[0,0]+aa/2, sensorPtOnGroundOrder[2,2]-bb/2, str(int(0.03*100)/100), color='b')
            ax2d.text(sensorPtOnGroundOrder[0,0], sensorPtOnGroundOrder[2,2]-bb, str(int(blurLowSensor*100)/100), color='b')

    else:
        ax.plot(sensorPtOnGroundOrder[:,0], sensorPtOnGroundOrder[:,1], sensorPtOnGroundOrder[:,2], c='m')
        ax2d.plot(sensorPtOnGroundOrder[:,0], sensorPtOnGroundOrder[:,2], 'm.-')
        if np.mod(iter,5)==0:
            ax2d.text(sensorPtOnGroundOrder[2,0], sensorPtOnGroundOrder[2,2], str(int(blurHighSensor*100)/100), color='m')
            ax2d.text(sensorPtOnGroundOrder[0,0]+aa/2, sensorPtOnGroundOrder[2,2]-bb/2, str(int(0.03*100)/100), color='m')
            ax2d.text(sensorPtOnGroundOrder[0,0], sensorPtOnGroundOrder[2,2]-bb, str(int(blurLowSensor*100)/100), color='m')

    allPt.append(sensorPtOnGroundOrder)
    ptGround.append(sensorPtOnGroundOrder)
    print("Need to calucate the area we see without intersection!!!")
plt.show()
    # print(tile area )
print((np.array(areaRes)*100*100)**0.5)
allPt = np.array(allPt)
allPt = np.array(allPt).reshape(allPt.shape[0]*allPt.shape[1],3)
import scipy
from scipy.spatial import ConvexHull, convex_hull_plot_2d
fig1, ax1 = plt.subplots(1,1,num=30)
ax1.plot(allPt[:,0], allPt[:,2],'.')
points = np.zeros((allPt.shape[0],2))
points[:,0] = allPt[:,0]
points[:,1] = allPt[:,2]
hull = ConvexHull(points)
hull.volume/((max(points[:,0]))-min(points[:,0]))

rect_x = (max(points[:,0]))-min(points[:,0])
rect_y = hull.volume/((max(points[:,0]))-min(points[:,0]))

print('x = ', int(rect_y),' ,y = ', int(rect_x), ', Area = ', int(rect_y*rect_x) )

plt.show()
1






