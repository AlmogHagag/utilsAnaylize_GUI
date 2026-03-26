'''
Levenberg-Marquardt:
--------------------

Ji = ∂f(xi,β)/∂β

f(xi,β) = f(xi,β0+δ) ≈ f(xi,β0) + Jiδ 

S(β0+δ) ≈ ∑[ (yi - f(xi,β0)) - Jiδ]^2

Taking the derivative:
(JT J)δ = JT[y - f(β0)]

δ = (JTJ)^(-1) JT [y - f(β0)]

In our case: (β0 = C0)
f(xi,β) = C
f(xi,β0) = C0

and :
J = ∂f(x,β)/∂β = ∂C/∂C = I 
J = I

Therfore:
(IT I)δ = IT[y - f(β0)] = [P - C]
δ = [P - C] 

β = β0 + δ: 
C = C0 + δ
'''