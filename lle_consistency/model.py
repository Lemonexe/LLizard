"""Gibbs-excess models: conventional UNIQUAC and NRTL.

All derivatives use complex steps, avoiding subtraction of nearly equal values.
Independent composition coordinates are x[:-1], with x[-1]=1-sum(x[:-1]).
"""
from dataclasses import dataclass
import numpy as np

R = 8.31446261815324


def jacobian(fun, x):
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.imag(fun(x.astype(complex) + 1e-25j * e)) / 1e-25
                            for e in np.eye(len(x))])


class GibbsExcessModel:
    """Properties and derivatives shared by thermodynamically consistent models."""

    def ge_rt(self, T, x):
        return np.asarray(x) @ self.ln_gamma(T,x)

    def dln_dx(self, T, x):
        return jacobian(lambda u:self.ln_gamma(T,np.r_[u,1-np.sum(u)]),np.asarray(x)[:-1])

    def dln_dT(self,T,x):
        return np.imag(self.ln_gamma(T+1e-25j,x))/1e-25

    def he(self,T,x):
        """Model-derived excess enthalpy, J/mol; not independent calorimetry."""
        return -R*T*T*(np.asarray(x)@self.dln_dT(T,x))

    def mixing_g(self,T,x):
        x=np.asarray(x)
        mask=x>0
        return np.sum(x[mask]*np.log(x[mask]))+self.ge_rt(T,x)


@dataclass
class UNIQUAC(GibbsExcessModel):
    components: list
    r: np.ndarray
    q: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        self.r, self.q, self.a, self.b = [np.asarray(v, float) for v in
                                        (self.r, self.q, self.a, self.b)]
        n = len(self.components)
        if n < 2 or len(set(self.components)) != n:
            raise ValueError('Need at least two distinct components')
        if self.r.shape != (n,) or self.q.shape != (n,) or self.a.shape != (n,n) or self.b.shape != (n,n):
            raise ValueError('Incompatible UNIQUAC array shapes')
        if not all(np.isfinite(v).all() for v in (self.r,self.q,self.a,self.b)) or np.any(self.r <= 0) or np.any(self.q <= 0):
            raise ValueError('Model parameters must be finite; r and q positive')
        if np.any(np.diag(self.a)) or np.any(np.diag(self.b)):
            raise ValueError('Self-interaction coefficients must be zero')

    @classmethod
    def from_dict(cls, d):
        if d.get('tau_convention') != 'exp(a+b/T)':
            raise ValueError('Explicit tau_convention="exp(a+b/T)" required')
        return cls(**{k:d[k] for k in ('components','r','q','a','b')})

    def subset(self, indices):
        return UNIQUAC([self.components[i] for i in indices],self.r[indices],self.q[indices],
                       self.a[np.ix_(indices,indices)],self.b[np.ix_(indices,indices)])

    def ln_gamma(self, T, x):
        x = np.asarray(x)
        # phi_i/x_i and theta_i/phi_i are evaluated without dividing by x_i.
        rx, qx = self.r @ x, self.q @ x
        phi_over_x = self.r / rx
        theta = self.q * x / qx
        ell = 5*(self.r-self.q)-self.r+1
        tau = np.exp(self.a+self.b/T)
        s = theta @ tau
        return (np.log(phi_over_x) + 5*self.q*np.log((self.q/self.r)*rx/qx)
                + ell - phi_over_x*(x@ell)
                + self.q*(1-np.log(s)-tau@(theta/s)))


@dataclass
class NRTL(GibbsExcessModel):
    """Aspen convention: tau_ij=a_ij+b_ij/T; G_ij=exp(-alpha_ij*tau_ij).

    alpha is a symmetric, temperature-independent nonrandomness matrix.
    No extended temperature terms are used.
    """
    components: list
    a: np.ndarray
    b: np.ndarray
    alpha: np.ndarray

    def __post_init__(self):
        self.a,self.b,self.alpha=[np.asarray(v,float) for v in (self.a,self.b,self.alpha)]
        n=len(self.components)
        if n<2 or len(set(self.components))!=n:
            raise ValueError('Need at least two distinct components')
        if any(v.shape!=(n,n) or not np.isfinite(v).all() for v in (self.a,self.b,self.alpha)):
            raise ValueError('NRTL matrices must be finite and match component count')
        if np.any(np.diag(self.a)) or np.any(np.diag(self.b)):
            raise ValueError('Self-interaction coefficients must be zero')
        if np.any(self.alpha<0) or not np.array_equal(self.alpha,self.alpha.T):
            raise ValueError('NRTL alpha must be nonnegative and symmetric')

    @classmethod
    def from_dict(cls,d):
        if d.get('tau_convention')!='a+b/T':
            raise ValueError('Explicit NRTL tau_convention="a+b/T" required')
        return cls(**{k:d[k] for k in ('components','a','b','alpha')})

    def subset(self,indices):
        return NRTL([self.components[i] for i in indices],
                    self.a[np.ix_(indices,indices)],self.b[np.ix_(indices,indices)],
                    self.alpha[np.ix_(indices,indices)])

    def ln_gamma(self,T,x):
        x=np.asarray(x)
        tau=self.a+self.b/T
        G=np.exp(-self.alpha*tau)
        denominator=x@G
        average=(x@(tau*G))/denominator
        return average+(G*(tau-average[None,:]))@(x/denominator)


def model_from_dict(config,model_type=None):
    """Explicit model dispatch; legacy configs without model_type mean UNIQUAC.

    An override selects a parser, never reinterprets incompatible conventions.
    """
    name=(model_type or config.get('model_type','UNIQUAC')).upper()
    if name not in ('UNIQUAC','NRTL'):
        raise ValueError(f'Unknown activity model: {name}')
    return {'UNIQUAC':UNIQUAC,'NRTL':NRTL}[name].from_dict(config)
