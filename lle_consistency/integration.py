"""Explicit integral form for a regular binary coexistence branch.

The integration starts at a MODEL coexistence pair (not an arbitrary observed
point). It follows differentiated isoactivity, equivalent to the coupled G-D
relations (Eq. 9). xI is the independent coordinate. Critical points and vertical
T(xI) tangents require a different parameterization and are rejected here.
"""
import numpy as np
from .model import R
from .numerics import activities,NumericalFailure


def binary_rhs(model,xI,state):
    T,xII=state
    if len(model.components)!=2: raise ValueError('Binary integration only')
    if not 0<xI<1 or not 0<xII<1 or T<=0:
        raise NumericalFailure('Integration left physical domain')
    x=np.array([xI,1-xI]); y=np.array([xII,1-xII])
    if abs(xI-xII)<1e-5:
        raise NumericalFailure('Singular/critical binary branch')
    A=y[0]/x[0]-y[1]/x[1]+y@model.dln_dx(T,x)[:,0]
    B=model.he(T,y)/(R*T*T)+y@model.dln_dT(T,x)
    if abs(B)<1e-14:
        raise NumericalFailure('Eq. 9 is singular in T(x); use x(T) instead')
    dTdx=-A/B
    fx=model.dln_dx(T,x)[:,0]+np.array([1/x[0],-1/x[1]])
    fy=model.dln_dx(T,y)[:,0]+np.array([1/y[0],-1/y[1]])
    rhs=fx+(model.dln_dT(T,x)-model.dln_dT(T,y))*dTdx
    dydx=float(fy@rhs/(fy@fy))
    return np.array([dTdx,dydx])


def integrate_binary_temperature(model,T0,xI0,xII0,targets,max_step=.25):
    """Integrate the regular coexistence branch in T from one common anchor.

    This is the inverse parameterization of Eq. 9, obtained by differentiating
    both isoactivity equations. It remains usable when T(x) is nearly vertical.
    """
    if max_step<=0: raise ValueError('Positive integration step required')
    def rhs(T,z):
        x=np.array([z[0],1-z[0]]); y=np.array([z[1],1-z[1]])
        if np.any(x<=0) or np.any(y<=0) or abs(z[0]-z[1])<1e-5:
            raise NumericalFailure('Temperature integration left distinct physical phases')
        fx=model.dln_dx(T,x)[:,0]+np.array([1/x[0],-1/x[1]])
        fy=model.dln_dx(T,y)[:,0]+np.array([1/y[0],-1/y[1]])
        matrix=np.column_stack([fx,-fy])
        if np.linalg.cond(matrix)>1e12:
            raise NumericalFailure('Singular coexistence branch in x(T)')
        return np.linalg.solve(matrix,model.dln_dT(T,y)-model.dln_dT(T,x))
    anchor=np.array([xI0,xII0],float)
    if np.max(abs(activities(model,T0,[xI0,1-xI0])-activities(model,T0,[xII0,1-xII0])))>1e-7:
        raise ValueError('Integration anchor must satisfy isoactivity')
    result=[]
    for target in targets:
        steps=max(1,int(np.ceil(abs(target-T0)/max_step))); h=(target-T0)/steps
        z=anchor.copy(); T=T0
        for _ in range(steps):
            k1=rhs(T,z); k2=rhs(T+h/2,z+h*k1/2)
            k3=rhs(T+h/2,z+h*k2/2); k4=rhs(T+h,z+h*k3)
            z+=h*(k1+2*k2+2*k3+k4)/6; T+=h
        rhs(target,z)  # Validate final state, including the zero-length case.
        result.append(z)
    return np.asarray(result)


def integrate_binary_branch(model,T0,xI0,xII0,targets,max_step=1e-4):
    """Return [T,xII] at each target xI, RK4 with user-controlled step size.

    Caller should compare runs with max_step and max_step/2 before using a
    difficult branch. No anchor residual is hidden in the integration constant.
    """
    if len(model.components)!=2 or max_step<=0: raise ValueError('Binary model and positive step required')
    initial=np.array([T0,xII0],float)
    delta=activities(model,T0,np.array([xI0,1-xI0]))-activities(model,T0,np.array([xII0,1-xII0]))
    if np.max(abs(delta))>1e-7: raise ValueError('Integration anchor must satisfy isoactivity')
    result=[]
    for target in targets:
        if not 0<target<1: raise ValueError('Target composition must be interior')
        steps=max(1,int(np.ceil(abs(target-xI0)/max_step)))
        h=(target-xI0)/steps; s=initial.copy(); x=xI0
        for _ in range(steps):
            k1=binary_rhs(model,x,s)
            k2=binary_rhs(model,x+h/2,s+h*k1/2)
            k3=binary_rhs(model,x+h/2,s+h*k2/2)
            k4=binary_rhs(model,x+h,s+h*k3)
            s+=h*(k1+2*k2+2*k3+k4)/6; x+=h
        if np.linalg.norm(np.array([target,1-target])-np.array([s[1],1-s[1]]))<1e-5:
            raise NumericalFailure('Integration reached single-phase limit')
        result.append(s)
    return np.asarray(result)
