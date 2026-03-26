import numpy as np
import matplotlib.pyplot as plt


# https://www.youtube.com/watch?v=0Vt1PJKAjxg&t=192s
'''
    L(x) = argmin ||X @ beta - y||_2 + gamma*||beta||_1
    The lasso solution give sparse X, 
    we use this algo for:
    1. Sparse solution.
    2. Dimension Reduction.
    3.Model Selection. 
'''

def clip(beta, alpa):
    clipped = np.minimum(beta,alpa)
    clipped = np.maximum(clipped,-alpa)
    return clipped


def proxL1Norm(betaHat, alpa, penalizeAll=True):
    
    out = betaHat - clip(betaHat,alpa)
    
    if not penalizeAll:
        out[0] = betaHat[0]
        
    return out


def solveLasso_proxGrad(X,y, gamma,d):
    maxIter = 300
    alpa = 0.005
    
    beta = np.zeros(d+1)
    costFunVals = np.zeros(maxIter)
    
    for n in range(maxIter):
        grad = X.T @ (X @ beta - y)
        beta = proxL1Norm(beta- alpa*grad, alpa*gamma)

        costFunVals[n] = np.linalg.norm(X@beta -y) + np.sum(np.abs(beta))
    
    return beta, costFunVals


def lasso():
    np.random.seed(1)
    N = 40
    d = 200
    nnx = 3
    
    # Create data for Lasso
    
    prm = np.random.permutation(d+1)
    betaTrue = np.zeros(d+1)
    betaTrue[prm[0:nnx]] = 5*np.random.randn(nnx)

    X = np.random.randn(N,d)
    X = np.insert(X,0,1,axis=1)

    noise = 0.001*np.random.randn(N)
    plt.figure(num=1)
    plt.stem(betaTrue)
    y = X @ betaTrue + noise
    gamma = 10
    
    
    # solveLasso_proxGrad
    beta, costFunVals = solveLasso_proxGrad(X,y, gamma,d)
    
    
    plt.figure(num=1)
    plt.stem(beta, 'r')
    
    plt.figure(num=2)
    plt.plot(costFunVals)
    plt.stem(costFunVals)

    
    xValu = np.arange(-np.pi, np.pi,0.1)
    betaHat = np.sin(xValu)

    alpa = 0.2
    proxExample = proxL1Norm(betaHat, alpa)

    plt.plot(xValu,betaHat)
    plt.plot(xValu, proxExample)
    plt.plot(xValu, proxExample)


if __name__ == "__main__":
    lasso()
    