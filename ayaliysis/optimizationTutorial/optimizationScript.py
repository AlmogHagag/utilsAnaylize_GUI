import numpy as np
# import cv2
from lasso import lasso

def optimization_AX_B():
    ''' argmain F(X) = argmain  ||AX - b||_2^2 = (AX-b)'(AX-b) = X'A'AX -b'AX - X'A'b + b'b,

    dF(X)/dx = 2A'(A - b)X

    X_n+1 = X_n - alpa * dF(X)/dx 

    '''


    alpa = 0.001
    sizeMatrix = 4
    iterMax = 90000
    error = np.zeros((iterMax,1))
    for i in range(100):

        A = np.random.randn(sizeMatrix,sizeMatrix)
        xSource = np.random.randn(sizeMatrix,1)
        xSource = xSource.astype('float64')
        A = A.astype('float64')
        A = A + 2*np.eye(A.shape[0])
        
        
        xSource = xSource-np.mean(xSource)
        xSource = xSource/(np.sum(xSource**2))**0.5 * xSource.shape[0]**0.5
        b = A @ xSource

        X = np.random.randn(sizeMatrix,1)
        
        error = 100
        errorCount = 1
        while  error> 0.000000002 and errorCount<iterMax :
            X = X - alpa * 2 * A.T @ (A@X - b) 
            error = (A@X-b).T @ (A@X-b)
            errorCount += 1
            # print(error)

        print('iter time = ', errorCount)
        
        Xls = np.linalg.lstsq(np.mat(A),b, rcond=None)

        p = np.abs(xSource-X).argmax()
        errorXls = np.abs(xSource-Xls[0]).max()/np.abs(xSource[p])
        errorX = np.abs(xSource-X).max()/np.abs(xSource[p])
        
        print('The errorX can be big becouse it may be that AX1=0 and AX2=0 X1!=X2 BECOUSE A IS SINGULAR')
        print(i, ' max error on X in errorXls ', errorXls *100)
        print(i, ' max error on X in  ', errorX *100)
        # print(i, ' np.linalg.lstsq  ',np.linalg.lstsq(A,b, rcond=None)   )

    print('max error on X in % ', errorX *100)



def optimization_AX():
    ''' argmain F(X) = argmain  ||AX||_2^2 = (AX)'(AX) = X'A'AX 
    dF(X)/dx = 2A'(A)X
    X_n+1 = X_n - alpa * dF(X)/dx 

    '''

    alpa = 0.001
    sizeMatrix = 4
    iterMax = 90000
    error = np.zeros((iterMax,1))
    for i in range(100):

        A = np.random.randn(sizeMatrix,sizeMatrix)
        xSource = np.random.randn(sizeMatrix,1)
        xSource = xSource.astype('float64')
        A = A.astype('float64')
        A = A + 2*np.eye(A.shape[0])
        # Create singlar matrix
        A[3,:] = np.random.randn(1)*A[0,:]+np.random.randn(1)*A[1,:] + np.random.randn(1)*A[2,:] 
        
        X = np.random.randn(sizeMatrix,1)
        
        error = 100
        errorCount = 1
        while  error> 0.001 and errorCount<iterMax :
            X = X - alpa * 2 * A.T @ (A@X) 
            error = (A@X).T @ (A@X)
            errorCount += 1
            print(error[0][0])

        print('iter time = ', errorCount)
        print('AX = ', A@X)
        

        p = np.abs(xSource-X).argmax()
        errorXls = np.abs(xSource-Xls[0]).max()/np.abs(xSource[p])
        errorX = np.abs(xSource-X).max()/np.abs(xSource[p])
        
        print('The errorX can be big becouse it may be that AX1=0 and AX2=0 X1!=X2 BECOUSE A IS SINGULAR')
        print(i, ' max error on X in errorXls ', errorXls *100)
        print(i, ' max error on X in  ', errorX *100)
        # print(i, ' np.linalg.lstsq  ',np.linalg.lstsq(A,b, rcond=None)   )

    print('max error on X in % ', errorX *100)



def optimization_AX_ST_Xn_equal_1():
    ''' 
        X = [x1,x2,..,xn-1, 1] - Is column vector.
        argmain F(X) = argmain  ||AX||_2^2 s.t Xn = 1 = (AX)'(AX) = X'A'AX;   dF(X)/d[x1,x2,..,xn-1] = A[0:n-1,:]
        dF(X)/d[x1,x2,..,xn-1] = 2A[0:n-1,:]'A[0:n-1,:][x1,x2,..,xn-1]
        X_n+1 = X_n - alpa * dF(X_n)/d[x1,x2,..,xn-1] 

    '''

    alpa = 0.01
    sizeMatrix = 4
    iterMax = 90000
    error = np.zeros((iterMax,1))
    for i in range(100):

        A = np.random.randn(sizeMatrix,sizeMatrix)
        xSource = np.random.randn(sizeMatrix,1)
        xSource = xSource.astype('float64')
        A = A.astype('float64')
        A = A + 2*np.eye(A.shape[0])
        # Create singlar matrix
        A[3,:] = np.random.randn(1)*A[0,:]+np.random.randn(1)*A[1,:] + np.random.randn(1)*A[2,:] 
        
        X = np.random.randn(sizeMatrix,1)
        X[-1] = 1
        
        n = X.shape[0]
        error = 100
        errorCount = 1
        while  error> 0.001 and errorCount<iterMax :
            A__ = A[0:n-1,:]
            X__ = X[0:n-1]
                
            X = X - alpa * 2 * A__.T @ A__ @ X
            error = (A@X).T @ A@X
            errorCount += 1
            print(error[0][0])


        print('iter time = ', errorCount)
        print('AX = ', A@X)
        
    
def optRotation2D(pt1, pt2):  
    '''
    pt1 = matchIm2Ortho['ptCurr']
    pt2 = matchIm2Ortho['orthoPt']
    
    pt1 = pt1 - np.mean(pt1,axis=0)
    pt2 = pt2 - np.mean(pt2,axis=0)
    
    meanNorm1 = np.linalg.norm(pt1, axis=1).mean()
    meanNorm2 = np.linalg.norm(pt2, axis=1).mean()
    pt1 = pt1/meanNorm1
    pt2 = pt2/meanNorm2
    
    fig, ax = plt.subplots(1,2,num=23)
    ax[0].plot(pt1[:,0], pt1[:,1], '.')
    ax[1].scatter(pt2[:,0], pt2[:,1], s=80, edgecolors='red',  facecolors='none')

    
    # estimate affine transform model using all coordinates
    model = EuclideanTransform()
    model.estimate(pt1, pt2)

    mSimilarity, inliers = ransac((pt1, pt2), EuclideanTransform, min_samples=2,
                                residual_threshold=0.2, max_trials=1000)
    outliers = (inliers == False)
    np.sum(inliers)
    scaleRanssac = (mSimilarity.params[0,0]**2+mSimilarity.params[0,1]**2)**0.5
    angleRanssac = np.arccos(mSimilarity.params[0,0]/scaleRanssac)*180/np.pi


    mSimilarity = trans.estimate_transform("similarity", matchIm2Ortho['ptCurr'][:,0:2], matchIm2Ortho['orthoPt'][:,0:2])

    
    
    '''
          
    pt1 = pt1 - np.mean(pt1,axis=0)
    pt2 = pt2 - np.mean(pt2,axis=0)
    
    fig, ax = plt.subplots(1,1,num=231)
    ax.plot(pt1[:,0], pt1[:,1], '.')
    ax.scatter(pt2[:,0], pt2[:,1], s=80, edgecolors='red',  facecolors='none')
        
    pt1Norm = 2**0.5 * pt1/np.linalg.norm(pt1, axis=1)[:,np.newaxis]
    pt2Norm = 2**0.5 * pt2/np.linalg.norm(pt2, axis=1)[:,np.newaxis]

    '''
       A[c;s] = y  c,s- ?
       cos = c, sin = s
       [pt1Norm_1,  pt1Norm_2  [c  = pt2Norm_1 
       pt1Norm_2, -pt1Norm_1]   s] = pt2Norm_2
       
    '''
    
    fig, ax = plt.subplots(1,1,num=23)
    ax.plot(pt1Norm[:,0], pt1Norm[:,1], '.')
    ax.scatter(pt2Norm[:,0], pt2Norm[:,1], s=80, edgecolors='red',  facecolors='none')
    
    
    A = np.zeros((2*pt1.shape[0], 2))
    count = 0
    for i in range(0,2*pt1.shape[0],2):
        A[i,0]   =  pt1Norm[count][0]
        A[i,1]   =   pt1Norm[count][1]
        A[i+1,0] =  pt1Norm[count][1]
        A[i+1,1]   =  -pt1Norm[count][0]
        count+=1
        
    y = pt2Norm.flatten()
            # print(i)
    x = np.linalg.lstsq(A,y,rcond=None)[0]
       
       
       
       
    
if __name__ == '__main__':
    
    print('number of optimization method/function')
    
    
    # optimization_AX_B()
    # optimization_AX()
    optimization_AX_ST_Xn_equal_1()
    # lasso()
    




