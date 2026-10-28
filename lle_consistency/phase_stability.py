"""Marcilla phase stability assessment at fixed T,p. Energies are in units of RT."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linprog, minimize, minimize_scalar
from scipy.special import expit, softmax

from .assessment import read_rows
from .model import model_from_dict
from .numerics import activities, logits

TPD_TOL = 1e-8
ROOT_TOL = 1e-9


def composition(v):
    return softmax(np.r_[v, 0.])


def feed_split(model, T, x, y):
    """Solve equality of activities AND the lever rule at the tie-line midpoint."""
    n = len(x) - 1
    feed = (x+y)/2

    def unpack(v):
        return composition(v[:n]), composition(v[n:2*n]), expit(v[-1])

    def residual(v):
        a,b,f = unpack(v)
        return np.r_[activities(model,T,a)-activities(model,T,b),
                     (f*a+(1-f)*b-feed)[:-1]]

    initial = np.clip(np.r_[logits(x),logits(y),0.], -49., 49.)
    fit = least_squares(residual, initial, bounds=(-50,50),
                        xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=500)
    a,b,f = unpack(fit.x)
    if np.max(abs(a-b)) < 1e-6 or min(f,1-f)<1e-8 or np.max(abs(residual(fit.x)))>ROOT_TOL:
        raise ValueError('No distinct isoactive, mass-balanced candidate near these observations')
    if (a-b)@(x-y)<0:
        a,b,f=b,a,1-f
    return a,b,float(f)


def edge_mesh(resolution):
    # Logarithmic samples cover both trace-solubility ends.
    trace = np.geomspace(1e-12,.05,60)
    return np.unique(np.r_[np.linspace(0,1,16*resolution+1), trace, 1-trace])


def edge_curve(model,T,i,j,u):
    w = np.zeros((len(u),len(model.components)))
    w[:,i],w[:,j] = u,1-u
    return w, np.array([model.mixing_g(T,v) for v in w])


def gaps(u,g):
    """Skipped intervals on the lower convex envelope of the sampled edge."""
    hull = []
    for k in range(len(u)):
        while len(hull)>=2:
            i,j = hull[-2:]
            if (g[j]-g[i])*(u[k]-u[j]) < (g[k]-g[j])*(u[j]-u[i]):
                break
            hull.pop()
        hull.append(k)
    output=[]
    for i,j in zip(hull,hull[1:]):
        if j>i+1:
            chord = np.interp(u[i:j+1],u[[i,j]],g[[i,j]])
            if max(g[i:j+1]-chord)>TPD_TOL:
                output.append([float(u[i]),float(u[j])])
    return output


class Surface:
    def __init__(self,model,T,resolution):
        self.model,self.T = model,T
        self.n=len(model.components)
        u=edge_mesh(resolution)
        self.edges={ij:edge_curve(model,T,*ij,u) for ij in combinations(range(self.n),2)}
        if any(not np.isfinite(energies).all() for _, energies in self.edges.values()):
            raise ValueError(f"Nonfinite mixing energy on a binary edge at {T:g} K. Check the model parameters.")
        self.mesh,self.neighbors = None,[]
        if self.n==3:
            triples=[(i,j,resolution-i-j) for i in range(resolution+1) for j in range(resolution+1-i)]
            index={v:k for k,v in enumerate(triples)}
            squared=np.square(np.array(triples,dtype=float))
            self.mesh=squared/squared.sum(axis=1)[:,None]
            self.energy=np.array([model.mixing_g(T,w) for w in self.mesh])
            if not np.isfinite(self.energy).all():
                raise ValueError(f"Nonfinite ternary mixing energy at {T:g} K. Check the model parameters.")
            for i,j,k in triples:
                adjacent=[(i+1,j-1,k),(i-1,j+1,k),(i+1,j,k-1),(i-1,j,k+1),
                          (i,j+1,k-1),(i,j-1,k+1)]
                self.neighbors.append([index[v] for v in adjacent if v in index])

    def minimum(self,mu,a,b):
        def distance(w):
            return float(self.model.mixing_g(self.T,w)-w@mu)
        candidates=[(distance(w),w) for w in (a,b)]
        for (i,j),(points,g) in self.edges.items():
            values=g-points@mu
            for k in [0,len(points)-1,int(np.argmin(values))]:
                candidates.append((values[k],points[k]))
            for k in np.flatnonzero((values[1:-1]<values[:-2]) & (values[1:-1]<=values[2:]))+1:
                def on_edge(t):
                    w=np.zeros(self.n)
                    w[i],w[j]=t,1-t
                    return w
                fit=minimize_scalar(lambda t:distance(on_edge(t)),bounds=(points[k-1,i],points[k+1,i]),
                                    method='bounded',options={'xatol':1e-14})
                candidates.append((fit.fun,on_edge(fit.x)))
        if self.n==3:
            values=self.energy-self.mesh@mu
            seeds=[self.mesh[k] for k,adj in enumerate(self.neighbors) if values[k]<=min(values[adj])]
            seeds.extend([a,b,np.ones(3)/3])
            seeds.extend(.8*np.eye(3)+.2/3)
            def objective(v):
                w=composition(v)
                delta=activities(self.model,self.T,w)-mu
                value=w@delta
                return value,(w*(delta-value))[:-1]
            for w in seeds:
                candidates.append((distance(w),w))
                interior=np.maximum(w,1e-8)
                fit=minimize(objective,logits(interior),jac=True,method='L-BFGS-B',bounds=[(-38,38)]*2,
                             options={'ftol':1e-15,'gtol':1e-12,'maxiter':250})
                candidates.append((distance(composition(fit.x)),composition(fit.x)))
        return min(candidates,key=lambda item:item[0])

    def competing_split(self,feed,a,b,f,witness):
        # LP convexifies the sampled surface at exactly the same feed. Up to n
        # support points can contribute, including a candidate three-liquid split.
        split_g=f*self.model.mixing_g(self.T,a)+(1-f)*self.model.mixing_g(self.T,b)
        if self.n==3:
            # Refine the three contacts and then impose the feed lever rule.
            def contacts(v):
                return np.array([composition(z) for z in v.reshape(3,2)])

            def differences(v):
                chemical=np.array([activities(self.model,self.T,w) for w in contacts(v)])
                return (chemical[1:]-chemical[0]).ravel()

            initial=np.clip(np.r_[logits(a),logits(b),logits(np.maximum(witness,1e-14))],-49.,49.)
            fit=least_squares(differences,initial,bounds=(-50,50),gtol=1e-14,
                              xtol=1e-14,ftol=1e-14,max_nfev=300)
            phases=contacts(fit.x)
            if np.linalg.cond(phases)<1e10 and max(abs(fit.fun))<ROOT_TOL:
                weights=np.linalg.solve(phases.T,feed)
                if min(weights)>0:
                    energy=sum(fraction*self.model.mixing_g(self.T,w)
                               for fraction,w in zip(weights,phases))
                    if energy<split_g:
                        minimum,_=self.minimum(activities(self.model,self.T,phases[0]),*phases[:2])
                        return dict(method='three isoactive liquids at same feed',
                                    energy_change_RT=float(energy-split_g),min_TPD_RT=float(minimum),
                                    compositions=phases.tolist(),mole_fractions=weights.tolist())
        blocks=[np.array([a,b,feed,witness]),*(points for points,_ in self.edges.values())]
        energies=[[self.model.mixing_g(self.T,w) for w in blocks[0]],*(g for _,g in self.edges.values())]
        if self.mesh is not None:
            blocks.append(self.mesh)
            energies.append(self.energy)
        points=np.vstack(blocks)
        fit=linprog(np.concatenate(energies),A_eq=points.T,b_eq=feed,bounds=(0,None),method='highs')
        if not fit.success:
            return {'solver_error':fit.message}
        active=fit.x>1e-8
        split_g=f*self.model.mixing_g(self.T,a)+(1-f)*self.model.mixing_g(self.T,b)
        return dict(method='sampled convex envelope at same feed',energy_change_RT=float(fit.fun-split_g),compositions=points[active].tolist(),
                    mole_fractions=fit.x[active].tolist())


def assess_stability(data,config,resolution=48):
    result, surfaces = assess_stability_rows(read_rows(data, 3), config, resolution)
    result["source_data"] = str(data)
    return result, surfaces


def assess_stability_rows(rows,config,resolution=48):
    """Assess validated (id, temperature, pressure, x, y) records."""
    if resolution<12:
        raise ValueError('Use at least 12 subdivisions')
    model=model_from_dict(config)
    if len(model.components)!=3:
        raise ValueError('Provide ternary parameters')
    points=[]
    surfaces={}
    topology=[]
    if 'pressure_kPa' in config and abs(rows[0][2]-config['pressure_kPa'])>1e-6:
        raise ValueError('Data pressure differs from model metadata')
    for ident,T,p,xraw,yraw in rows:
        active=np.flatnonzero((xraw+yraw)>0)
        x,y=xraw[active]/xraw.sum(),yraw[active]/yraw.sum()
        key=T,tuple(active)
        if key not in surfaces:
            surfaces[key]=Surface(model.subset(active),T,resolution)
        surface=surfaces[key]
        row=dict(id=ident,T_K=T,p_kPa=p,components=surface.model.components,
                 observed_I=x.tolist(),observed_II=y.tolist(),feed=((x+y)/2).tolist(),
                 observed_log_activity_residual=(activities(surface.model,T,x)-activities(surface.model,T,y)).tolist())
        points.append(row)
        try:
            a,b,f=feed_split(surface.model,T,x,y)
        except ValueError as exc:
            row.update(status='unresolved',reason=str(exc))
            continue
        mu=activities(surface.model,T,a)
        minimum,w=surface.minimum(mu,a,b)
        row.update(calculated_I=a.tolist(),calculated_II=b.tolist(),phase_I_fraction=f,
                   max_log_activity_residual=float(max(abs(mu-activities(surface.model,T,b)))),
                   max_balance_residual=float(max(abs(f*a+(1-f)*b-(x+y)/2))),
                   residual_I=(a-x).tolist(),residual_II=(b-y).tolist(),
                   min_TPD_RT=float(minimum),min_location=w.tolist(),
                   status='lower_energy_found' if minimum < -TPD_TOL else 'no_lower_energy_found')
        if minimum < -TPD_TOL:
            try:
                row['competing_split']=surface.competing_split((x+y)/2,a,b,f,w)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                row['competing_split']={'solver_error':str(exc)}
    for T in sorted({r[1] for r in rows}):
        key=T,tuple(range(3))
        if key not in surfaces:
            surfaces[key]=Surface(model,T,resolution)
    for (T,ids),surface in surfaces.items():
        if len(ids)==3:
            for (i,j),(w,g) in surface.edges.items():
                topology.append(dict(T_K=T,pair=[model.components[i],model.components[j]],
                                     sampled_gap_endpoints_x_first=gaps(w[:,i],g)))
    return dict(model=config,resolution=resolution,TPD_tolerance_RT=TPD_TOL,
                root_tolerance=ROOT_TOL,edges=topology,points=points),surfaces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('--output',type=Path,required=True,help='Output file prefix')
    parser.add_argument('--resolution',type=int,default=48)
    args=parser.parse_args()
    result,_=assess_stability(args.data,json.loads(args.model.read_text()),args.resolution)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fields=['id','T_K','p_kPa','components','status','min_TPD_RT','min_location','max_log_activity_residual',
            'max_balance_residual','residual_I','residual_II']
    with args.output.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result['points'])


if __name__=='__main__': main()
