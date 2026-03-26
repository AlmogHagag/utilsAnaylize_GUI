import numpy as np
import matplotlib.pyplot as plt
import torch
import matplotlib.cm as cm

'''

Optimization airplane position 
------------------------------
Cp - ?

Pt[i] - Point on ground
Cp - Plane position

b = E[Pt[i]]

L(C) = ∑ || ||Cp-Pt[i]||^2 -R[i]^2 ||^2
= ∑ || || Cp - Pt[i] -b + b ||^2 -R[i]^2 ||^2 = 
= ∑ || || (Cp -b)  - (Pt[i] - b) ||^2  -  R[i]^2 ||^2 =
= ∑ || || C  - P[i] ||^2  -  R[i]^2 ||^2 

P[i] = Pt[i] - b

C = [Cx, Cy, Cz]
P[i] = [Px[i], Py[i], Pz[i]]
R[i] - scalar


J = d L(C)/ dC = ∑( || ||C-P[i]||^2 -R[i]^2 ||^2 )= ∑( 2 (||C-P[i]||^2 -R[i]^2) (d(||C-P[i]||^2 -R[i]^2)/dC) = 
= ∑ ( 2 (||C-P[i]||^2 -R[i]^2) 2 (C-P[i]) ) = ∑ ( 4 (||C-P[i]||^2 -R[i]^2)  (C-P[i]) ) 


C(n) = C(n-1) - lamda * J(n-1)

'''

# %% momentom  


num_iterations = 150

P = 500 * torch.randn(50, 2)
P = P - torch.mean(P, 0) 

# Initialize C as a tensor that requires gradient (2D point in this case)
Cref = torch.mean(P, 0)
r = np.array([torch.linalg.norm(Cref - P[i]) for i in range(P.shape[0])], np.float32)

C = Cref + torch.randn(1,2)
C.requires_grad_()

# Define the loss function
def loss_fn(C, P, r):
    loss = 0.0
    for i in range(P.shape[0]):
        dist_sq = torch.sum((C - P[i])**2)  # Squared distance between C and P[i]
        loss += (dist_sq - r[i]**2)**2  # Apply the given formula
    return loss

# Create an optimizer (e.g., Adam or SGD)
optimizer = torch.optim.Adam([C], lr=0.01)

# Training loop
for it in range(num_iterations):
    
    optimizer.zero_grad()  # Clear the gradients
    loss = loss_fn(C, P, r) # Compute the loss  
    loss.backward() # Backpropagate to compute the gradient of the loss with respect to C
    optimizer.step() # Update C using the optimizer
    
    print(f"Iteration {it}: Loss = {loss.item()}, C = {C.detach().numpy().squeeze()}")  # Print loss and current C

# Final optimized C
print('------------------------------------------------')
print(C.detach().numpy() - Cref.detach().numpy())
print('------------------------------------------------')


# %% gradiant desent 

# -------------------------------------------------------------------------
# -------------------------------------------------------------------------

# Hyperparameters
learning_rate = 1
P = 500 * np.random.randn(50, 2)
b =  np.mean(P, 0) 
P = P - b 
Cref = np.mean(P, 0)
C = Cref + 10*np.random.randn(2)
r = np.array([np.linalg.norm(Cref - P[i]) for i in range(P.shape[0])], np.float32)

count = 0
mPointsOnGround = P.shape[0]
# Loss function L(C)
def loss(C, P, r):
    return np.sum([(np.linalg.norm(C - P[i])**2 - r[i]**2)**2 for i in range(mPointsOnGround)])


def numDigits(num):
    numDigits_ = 0
    num = np.abs(num)
    while num>1:
        numDigits_ = numDigits_ + 1
        num = num/10
    return numDigits_


# Gradient of the loss function
def gradient(C, P, r, count):
    grad = np.zeros_like(C)
    for i in range(P.shape[0]):
        dist_sq = np.linalg.norm(C - P[i])**2
        diff =  dist_sq - r[i]**2
        grad += 4 * diff * (C - P[i])
    
    if np.abs(grad).max()>1e3:
        # print('grad is large  ', count)
        count = count + 1
        m = numDigits(np.abs(grad).max())
        grad = grad / 10**m
         
    # grad = np.clip(grad, -1e3, 1e3)  # Clipping to a reasonable range
    return grad, count

C_list = []
C_list.append(C)



# Gradient Descent Optimization
for it in range(num_iterations):
    
    grad, count = gradient(C, P, r, count)
    if np.any(np.isnan(grad)):
        grad = gradient(C, P, r, count)

    if np.any(np.isnan(C -  learning_rate*grad)):
        print(C)
    C = C -  learning_rate*grad
    C_list.append(C)
    # Optionally, print loss every 100 iterations
    current_loss = loss(C, P, r)
    print(f"Iteration {it}, Loss: {current_loss}, C-CRef: {np.linalg.norm(C-Cref)}")
    
print('count = ', count)

print(C - Cref)
#---------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------

# %%


P = 100 * np.random.randn(50, 2)
b = np.mean(P, 0)
P = P -  b
Cref = np.mean(P,0)
r = np.array([np.linalg.norm(Cref - P[i]) for i in range(P.shape[0])], np.float32)


C = Cref + 10 * np.random.randn(2)
lamda = 1


Clist = []
Clist.append(C)

current_loss = [ (np.linalg.norm(Cref-P[j])**2 -r[j]**2 )**2  for j in range(P.shape[0])]   
print(np.sum(current_loss))


count = 0

for i in range(100):
    
    J =   np.sum(np.array([ 4 * ( np.linalg.norm(C-P[j])**2 - r[j]**2) * (C-P[j])    for j in range(P.shape[0])  ], np.float32), 0)
    if np.abs(J).max()>1e3:
        # print('grad is large  ', count)
        count = count + 1
        m = numDigits(np.abs(J).max())
        J = J / 10**m
    
    grad, count = gradient(C, P, r, count)

    Clist.append(C - lamda *J)
    C = C - lamda *J
    current_loss = np.sum( [ (np.linalg.norm( C-P[j ])**2 -r[j]**2 )**2  for j in range(P.shape[0])])
    
    print(f"Iteration {i}, Loss: {current_loss}, C-CRef: {np.linalg.norm(C-Cref)}")


print('--------------------------')
print(C - Cref)
print('--------------------------')


    # print(np.min(dPerPoint), '  ', np.sum(dPerPoint), ' ', Clist)
    
    
    
    
    
    