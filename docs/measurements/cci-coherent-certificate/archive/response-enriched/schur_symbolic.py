"""Exact rational symbolic check of complex-symmetric Galerkin identity and passivity."""
import sympy as s
I=s.I
D=s.Matrix([[3-I,s.Rational(1,2)],[s.Rational(1,2),5-2*I]])
C=s.Matrix([[1,2],[3,-1]]);Q=s.Matrix([[1],[2]])/s.sqrt(5)
Z=Q*(Q.T*D*Q).inv()*Q.T*C;R=C-D*Z
sigma=C.T*D.inv()*C;sr=C.T*Z
clean=lambda A:A.applyfunc(s.simplify)
assert clean(Q.T*R)==s.zeros(1,2)
assert clean(sigma-sr-R.T*D.inv()*R)==s.zeros(2)
W=(D.conjugate().T-D)/(2*I)
assert clean((sr-sr.conjugate().T)/(2*I)-Z.conjugate().T*W*Z)==s.zeros(2)
print('exact complex-symmetric residual identity and Galerkin optical identity verified')
