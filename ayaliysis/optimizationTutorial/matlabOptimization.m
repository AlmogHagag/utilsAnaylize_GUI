%{ 

    Optimization airplane position 
    ------------------------------
    Cp - ?

    Pt[i] - Point on ground
    Cp - Plane position

    b = E[Pt[i]]

    L(C) = ∑ || ||Cp-Pt[i]||^2 -R[i]^2 ||^2

    L(C) = ∑ || ||Cp-Pt[i]||^2 -R[i]^2 ||^2 = 
    b = E[Pt[i]]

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
%} 


% Hyperparameters for Optimization.

learning_rate = 1;
P = 500 * randn(50, 2);
b = mean(P, 1);
P = P - b; 
Cref = mean(P, 1);
C = Cref + 10 * randn(1, 2);
r = zeros(size(P, 1), 1);

for i = 1:size(P, 1)
    r(i) = norm(Cref - P(i, :));
end

count = 0;
mPointsOnGround = size(P, 1);

% Loss function L(C)
function L = loss(C, P, r)
    mPointsOnGround = size(P, 1);
    L = 0;
    for i = 1:mPointsOnGround
        dist_sq = norm(C - P(i, :))^2;
        diff = dist_sq - r(i)^2;
        L = L + diff^2;
    end
end

% Count digits in a number
function numDigits_ = numDigits(num)
    numDigits_ = 0;
    num = abs(num);
    while num > 1
        numDigits_ = numDigits_ + 1;
        num = num / 10;
    end
end

% Gradient of the loss function
function [grad, count] = gradient(C, P, r, count)
    grad = zeros(size(C));
    for i = 1:size(P, 1)
        dist_sq = norm(C - P(i, :))^2;
        diff = dist_sq - r(i)^2;
        grad = grad + 4 * diff * (C - P(i, :));
    end
    
    if max(abs(grad)) > 1e3
        count = count + 1;
        m = numDigits(max(abs(grad)));
        grad = grad / 10^m;
    end
end

% Store the C values
C_list = {};
C_list{1} = C;

% Number of iterations
num_iterations = 1000;

% Gradient Descent Optimization
for it = 1:num_iterations
    [grad, count] = gradient(C, P, r, count);
    
    if any(isnan(grad))
        [grad, count] = gradient(C, P, r, count);
    end
    
    if any(isnan(C - learning_rate * grad))
        disp(C);
    end
    
    C = C - learning_rate * grad;
    C_list{it+1} = C;
    
    % Optionally, print loss every 100 iterations
    current_loss = loss(C, P, r);
    fprintf('Iteration %d, Loss: %f, C-CRef: %f\n', it, current_loss, norm(C - Cref));
end

fprintf('count = %d\n', count);
disp(C - Cref);
