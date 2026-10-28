"""Point and dataset scores with explicit method and uncertainty provenance."""
import csv
import numpy as np
from .model import model_from_dict,jacobian
from .integration import integrate_binary_branch
from .numerics import (NumericalFailure,equilibrium,temperature_at_composition,
                       zeta,stability_screen,activities)


def score(residual,sigma,kappa):
    residual=np.asarray(residual,float); sigma=np.asarray(sigma,float)
    b=kappa*sigma-np.abs(residual)
    return dict(residual=residual.tolist(),sigma=sigma.tolist(),b=b.tolist(),
                passed=(b>0).tolist())


def aggregate(scores,kappa):
    if not scores: return dict(status='unavailable',n=0)
    b=np.array([s['b'] for s in scores]); b=b.reshape(len(scores),-1)
    residual=np.array([s['residual'] for s in scores]).reshape(b.shape)
    sigma=np.array([s['sigma'] for s in scores]).reshape(b.shape)
    return dict(n=len(scores),mean_b=b.mean(axis=0).tolist(),
                VPN_percent=(100*(b>0).mean(axis=0)).tolist(),
                criterion_met=bool(np.all(b.mean(axis=0)>0) and np.all((b>0).mean(axis=0)>.5)),
                kappa_grid={str(k):bool(np.all((k*sigma-abs(residual)).mean(axis=0)>0)
                                          and np.all((k*sigma>abs(residual)).mean(axis=0)>.5))
                            for k in range(1,11)})


def read_rows(path,n):
    with open(path,newline='') as f:
        rows=list(csv.DictReader(f))
    return parse_rows(rows, n)


def parse_rows(rows, n):
    """Validate in-memory CSV-style rows without mutating their inputs."""
    rows = [dict(row) for row in rows]
    if not rows: raise ValueError('Empty dataset')
    result=[]
    for i,r in enumerate(rows):
        T=float(r['T_K']); p=float(r['p_kPa'])
        if n==2:
            for phase in ('I','II'):
                key=f'x{phase}_2'
                if not r.get(key): r[key]=str(1-float(r[f'x{phase}_1']))
        x=np.array([float(r[f'xI_{j+1}']) for j in range(n)])
        y=np.array([float(r[f'xII_{j+1}']) for j in range(n)])
        if not np.isfinite(np.r_[T,p,x,y]).all() or T<=0 or p<=0 or np.any(x<0) or np.any(y<0) or np.any(x>1) or np.any(y>1):
            raise ValueError(f'Invalid row {i+1}')
        if max(abs(x.sum()-1),abs(y.sum()-1))>2e-4+1e-12:
            raise ValueError(f'Composition closure exceeds rounding tolerance at row {i+1}')
        if np.any((x==0)!=(y==0)):
            raise ValueError(f'One-sided zero in row {i+1}: supply detection-limit treatment explicitly')
        result.append((r.get('id',str(i+1)),T,p,x,y))
    if np.ptp([r[2] for r in result])>1e-6:
        raise ValueError('Only isobaric datasets supported; split by pressure')
    return result


def _assess_exploratory(data_path,config,kappa=3.,stability_resolution=24,model_type=None):
    if not np.isfinite(kappa) or kappa<=0: raise ValueError('kappa must be positive')
    full=model_from_dict(config,model_type); n=len(full.components)
    if n not in (2,3): raise ValueError('Only binary and ternary systems supported')
    rows=read_rows(data_path,n)
    u=config['uncertainty']; coverage=float(u['input_coverage_factor'])
    sigmas=np.array([u['T_expanded'],u['xI_expanded'],u['xII_expanded']],float)/coverage
    if coverage<=0 or not np.isfinite(sigmas).all() or np.any(sigmas<=0):
        raise ValueError('Positive uncertainties and input coverage factor required')
    bounds=config.get('T_bounds_K',[min(r[1] for r in rows)-20,max(r[1] for r in rows)+20])
    if len(bounds)!=2 or not 0<bounds[0]<bounds[1]: raise ValueError('Invalid temperature bounds')
    if 'pressure_kPa' in config and abs(rows[0][2]-config['pressure_kPa'])>1e-6:
        raise ValueError('Data pressure differs from model metadata')
    points=[]
    for ident,T,p,xraw,yraw in rows:
        active=np.flatnonzero((xraw>0)|(yraw>0))
        x=xraw[active]/xraw[active].sum(); y=yraw[active]/yraw[active].sum()
        model=full.subset(active); m=len(active)
        out=dict(id=ident,T_K=T,p_kPa=p,active_components=model.components,
                 method='binary' if m==2 else 'exploratory_ternary',
                 closure_correction_I=(x-xraw[active]).tolist(),closure_correction_II=(y-yraw[active]).tolist(),
                 xI_observed=x.tolist(),xII_observed=y.tolist(),warnings=[])
        if m<2: raise ValueError('At least two active components required')
        if min(x.min()/sigmas[1],y.min()/sigmas[2])<3:
            out['warnings'].append('Trace fraction below 3 standard uncertainties: ratio/delta-method zeta uncertainty is unreliable; no confidence interpretation.')
        out['ln_activity_difference']= (activities(model,T,x)-activities(model,T,y)).tolist()
        out['hE_observed_J_mol']=[float(model.he(T,x)),float(model.he(T,y))]
        try:
            a,b=equilibrium(model,T,x,y)
            out.update(xI_calculated=a.tolist(),xII_calculated=b.tolist(),
                       xI_score=score(x-a,np.full(m,sigmas[1]),kappa),
                       xII_score=score(y-b,np.full(m,sigmas[2]),kappa),
                       minimum_grid_TPD_RT=stability_screen(model,T,a,b,stability_resolution))
            for phase,xx,yy,aa,bb in [('I',x,y,a,b),('II',y,x,b,a)]:
                try:
                    ze=yy[-1]/xx[-1]-yy[:-1]/xx[:-1]
                    zc=zeta(model,T,aa,bb)
                    def observable(v):
                        xx=np.r_[v[:m-1],1-np.sum(v[:m-1])]
                        yy=np.r_[v[m-1:],1-np.sum(v[m-1:])]
                        return yy[-1]/xx[-1]-yy[:-1]/xx[:-1]
                    J=jacobian(observable,np.r_[xx[:-1],yy[:-1]])
                    sx,sy=(sigmas[1],sigmas[2]) if phase=='I' else (sigmas[2],sigmas[1])
                    # Explicit assumption: independent first m-1 fractions; last is closure.
                    var=np.r_[np.full(m-1,sx*sx),np.full(m-1,sy*sy)]
                    sz=np.sqrt((J*J)@var)
                    out['zeta_'+phase]=dict(observed=ze.tolist(),calculated=zc.tolist(),
                                           **score(ze-zc,sz,kappa))
                except (NumericalFailure,np.linalg.LinAlgError) as exc:
                    out['warnings'].append(f'zeta {phase} unavailable: {exc}')
        except (NumericalFailure,np.linalg.LinAlgError) as exc:
            out['warnings'].append(str(exc))
        for phase,xx,yy in [('I',x,y),('II',y,x)]:
            try:
                if m==2 and 'xI_calculated' in out:
                    aa,bb=(np.asarray(out['xI_calculated']),np.asarray(out['xII_calculated'])) if phase=='I' else (np.asarray(out['xII_calculated']),np.asarray(out['xI_calculated']))
                    step=min(1e-4,max(abs(xx[0]-aa[0])/20,1e-8))
                    coarse=integrate_binary_branch(model,T,aa[0],bb[0],[xx[0]],max_step=step)[0]
                    fine=integrate_binary_branch(model,T,aa[0],bb[0],[xx[0]],max_step=step/2)[0]
                    tc=float(fine[0])
                    if abs(coarse[0]-tc)>sigmas[0]/100 or not bounds[0]<=tc<=bounds[1]:
                        raise NumericalFailure('Integral prediction failed step-refinement check or temperature bounds')
                    out['T'+phase+'_method']='Eq. 9 equivalent binary RK4 integration; step refinement checked'
                else:
                    tc,_=temperature_at_composition(model,T,xx,yy,bounds)
                    out['T'+phase+'_method']='implicit isoactivity locus'
                out['T'+phase+'_calculated_K']=tc
                out['T'+phase+'_score']=score(T-tc,sigmas[0],kappa)
            except (NumericalFailure,np.linalg.LinAlgError) as exc:
                out['warnings'].append(f'T({phase}) unavailable: {exc}')
        points.append(out)
    metrics=['xI_score','xII_score','TI_score','TII_score','zeta_I','zeta_II']
    main_points=[pt for pt in points if len(pt['active_components'])==n]
    summaries={key:aggregate([pt[key] for pt in main_points if key in pt],kappa) for key in metrics}
    for key,s in summaries.items(): s['missing']=len(main_points)-s['n']
    boundary_summaries={}
    for pt in points:
        if len(pt['active_components'])<n:
            group=' + '.join(pt['active_components'])
            boundary_summaries.setdefault(group,[]).append(pt)
    boundary_summaries={group:{key:aggregate([pt[key] for pt in pts if key in pt],kappa) for key in metrics}
                        for group,pts in boundary_summaries.items()}
    ternary=n==3
    # Use the first m-1 independent composition coordinates in the binary rule;
    # the two binary components give identical absolute residuals.
    def approved_at(k):
        for phase in ('I','II'):
            alternatives=[]
            for key in ('x'+phase+'_score','T'+phase+'_score'):
                s=summaries[key]
                alternatives.append(s.get('kappa_grid',{}).get(str(k),False) and s['missing']==0)
            if not any(alternatives): return False
        s=summaries['zeta_I']
        return s.get('kappa_grid',{}).get(str(k),False) and s['missing']==0
    unstable=any(p.get('minimum_grid_TPD_RT',0)<-1e-7 for p in points)
    # Arbitrary requested kappa (not just the integer quality scan).
    phase_ok=all(any(summaries[key].get('criterion_met',False) and summaries[key]['missing']==0
                        for key in ('x'+phase+'_score','T'+phase+'_score')) for phase in ('I','II'))
    diff_ok=summaries['zeta_I'].get('criterion_met',False) and summaries['zeta_I']['missing']==0
    verdict=('not_applicable_to_ternary' if ternary else
             'model_stability_failed' if unstable else
             'incomplete' if not all('xI_score' in p and 'zeta_I' in p for p in points) else
             'conditionally_accepted' if phase_ok and diff_ok else 'rejected_data_model_pair')
    return dict(method='exploratory ternary extension of Eqs. 8; binary formulas on binary boundary rows' if ternary else 'binary Eqs. 9-17',
                kappa=kappa,model_type=type(full).__name__,model_config=config,standard_uncertainties=dict(T_K=sigmas[0],xI=sigmas[1],xII=sigmas[2]),
                verdict=verdict,kappa_min_integer_scan_1_to_10=None if ternary or unstable else next((k for k in range(1,11) if approved_at(k)),None),
                stability_screen_failed=unstable,summaries=summaries,boundary_summaries=boundary_summaries,points=points,
                limitations=[
                    'The assessed object is the data + fitted model. No independent hE or VLE validation is supplied.',
                    'Fixed-T compositions use the implicit isoactivity locus. Binary T(x) uses differentiated-isoactivity RK4 integration equivalent to Eq. 9, anchored at model coexistence at the observed T; a half-step check is required. Ternary T(x) uses an implicit solve.',
                    'Ternary scores and aggregate criteria are exploratory; the paper validates the acceptance/quality rules only for binary systems.',
                    'At fixed T, ternary predictions hold organic x1 fixed to select a point on the 1D coexistence curve. Its zero residual is an imposed constraint.',
                    'Expanded 95% uncertainties are divided by the explicitly configured input coverage factor.',
                    'Composition covariance assumes independent first n-1 fractions and last fraction determined by closure; no parameter covariance is available.',
                    'zeta uses first-order propagation of observed composition uncertainty only, as a conditional metric; trace ratios can invalidate this approximation.',
                    'TPD uses a finite simplex grid: negative values identify instability, nonnegative values do not certify global stability.',
                    'Zero in both phases removes that component and tests the binary subsystem. No arbitrary pseudocounts are inserted.',
                    'Temperature searches are bounded; failed or singular predictions are retained as unavailable, never as passing.'])


def assess(data_path,config,kappa=3.,stability_resolution=24,model_type=None,allow_exploratory_ternary=False):
    """Binary is the default; the non-published ternary extension requires opt-in."""
    model=model_from_dict(config,model_type)
    if len(model.components)==2:
        from .binary import assess_binary
        return assess_binary(data_path,config,kappa,stability_resolution,model_type)
    if not allow_exploratory_ternary:
        raise ValueError('Ternary assessment is exploratory and disabled by default. Extract binary boundary datasets, or explicitly set allow_exploratory_ternary=True / --exploratory-ternary.')
    return _assess_exploratory(data_path,config,kappa,stability_resolution,model_type)
