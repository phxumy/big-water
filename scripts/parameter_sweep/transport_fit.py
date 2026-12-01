"""Calibrate on early axial old-mass CDFs and test on later, withheld refill snapshots."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

SCRIPTS=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SCRIPTS/'run_simulation'),str(SCRIPTS/'visualization')]
from transport_model import Bottle,Cycle,parameters
from transport_run import OUT,THRESHOLDS,outlet_segments,crossing_fraction,save_csv
from transport_cfd_compare import fe_samples,fv_samples
from residence_figures import RAW,BLUE,RED,save,plt

END=float(np.genfromtxt(RAW/'axis_refill_base_integrals.csv',delimiter=',',names=True)['time_s'][-1])
TRAIN=(.2,.7,2.)
HOLD=(5.,10.,END)
OBS=TRAIN+HOLD
DEFAULT=(.70,.09)


def cdfs(b,samples,height,source):
    r,z,v,c,w=samples
    if source=='COMSOL':
        floor=b.depth*np.interp(r/b.rad,[0,.36,.56,.70,.84,1],[1,.55,0,.45,0,.15])
        radial=r/b.rad
    else:
        floor=b.depth*np.maximum(0.,1-(r/(.85*b.rad))**2)
        radial=r/b.bounds(z)[1]
    eta=(z-floor)/(height-floor)
    old=v*c
    return np.array([old[eta<=k].sum()/old.sum() for k in (.3,.7,.2)]+
                    [np.average(w[radial<=.25],weights=v[radial<=.25]),
                     np.average(w[radial>=.75],weights=v[radial>=.75])])


def targets(case):
    b=Bottle(parameters(),8,12)
    fields=np.genfromtxt(RAW/f'axis_refill_{case}_fields.csv',delimiter=',',names=True)
    tri=np.loadtxt(RAW/f'axis_refill_{case}_triangles.csv',delimiter=',',skiprows=1,dtype=int,ndmin=2)
    result=[]
    for t in OBS:
        nodes=np.sort(fields[np.isclose(fields['time_s'],t,rtol=1e-12,atol=1e-14)],order='node')
        result.append(cdfs(b,fe_samples(nodes,tri),nodes['z_m'].max(),'COMSOL'))
    return np.asarray(result)


def simulate(strength,spread,grid,observations):
    cfg=parameters()
    b=Bottle(cfg,*grid)
    m=cfg['residual_ml']*b.w
    eye=sparse.eye(m.size,format='csc')
    prev=0.
    samples=[]
    qt=cfg['refill_ml_s']
    times=sorted({x for x in (.02,.05,.1,.2,.4,.7,1.,1.5,2.,3.,5.,7.,10.,12.,END) if x<=max(observations)})
    def water(t):
        return cfg['residual_ml']+qt*(t-.05*(-np.expm1(-t/.05)))
    for t in times:
        vol=water(t)
        n=max(1,int(np.ceil(np.log(vol/water(prev))/(np.log(cfg['volume_ml']/cfg['residual_ml'])/96))))
        steps=np.linspace(prev,t,n+1)
        for t0,t1 in zip(steps[:-1],steps[1:]):
            va,vb=water(t0),water(t1)
            adv,_=b.refill_advection((va+vb)/2,strength,spread)
            diff=b.diffusion((va+vb)/2,cfg['diffusivity_m2_s'])
            m=spsolve(eye-(vb-va)/vb*adv-(t1-t0)*diff,m)
        if t in observations:
            prog=fv_samples(b,vol,m,qt*(-np.expm1(-t/.05)),strength,spread)
            samples.append(cdfs(b,prog,np.interp(vol,b.v,b.z),'FV'))
        prev=t
    return np.asarray(samples)


def training(task):
    strength,spread,truth,kind=task
    p=simulate(strength,spread,(32,88),TRAIN)
    return dict(round=kind,return_strength=strength,jet_spread=spread,
                train_rmse=float(np.sqrt(np.mean((p[:,:2]-truth)**2))))


def conditional_case(cfg,params,grid):
    local=dict(cfg,transport_return_strength=params[0],transport_jet_spread=params[1])
    c=Cycle(local,*grid,96,16)
    lam,shape,k,res=c.mode()
    m=c.b.w.copy()
    hit={}
    direct=grid==(60,164)
    clock_integral=0.
    cycles=[dict(cycle=0,time_s=0.,S=float(m.sum()),V_old_ml=c.v0)]
    for n in range(1,int(cfg['cycles'])+1):
        for step in c.steps:
            if step.kind=='drain':
                s=m.sum()
                t=(n-1)*c.period+step.t0
                for dt,dm in outlet_segments(c,step,m):
                    for lim in THRESHOLDS:
                        f=crossing_fraction(s,dm,lim)
                        if f is not None and lim not in hit:
                            hit[lim]=dict(time_h=(t+f*dt)/3600,cycle=n)
                    clock_integral+=dt*(s-.5*dm)
                    t+=dt
                    s-=dm
            else:
                clock_integral+=(step.t1-step.t0)*m.sum()
            m=step.run(m)
        cycles.append(dict(cycle=n,time_s=n*c.period,S=float(m.sum()),V_old_ml=float(m.sum()*c.v0)))
        if len(hit)==len(THRESHOLDS) and not direct:
            break
    result=dict(nr=grid[0],nz=grid[1],lambda_max=float(lam),tau_h=float(-c.period/3600/np.log(lam)),
                mode_residual=res,thresholds=hit)
    if direct:
        save_csv('transport_fit_cycles.csv',cycles)
        peak=int(np.argmax(shape/c.b.w))
        rc,zc=c.b.centers(c.v0)
        upper=float(np.max(c(shape)/shape))
        result.update(mean_residence_100_cycles_h=clock_integral/3600,
                      mean_tail_upper_h=float(c.period/3600*np.max(m/shape)/(1-upper)),
                      mode_peak_r_mm=float(rc.ravel()[peak]*1000),mode_peak_z_mm=float(zc.ravel()[peak]*1000),
                      second_cycle_old_ml=cycles[2]['V_old_ml'],
                      last_direct_ratio=cycles[-1]['S']/cycles[-2]['S'],
                      final_mode_shape_L1=float(np.linalg.norm(m/m.sum()-shape,1)))
    return result


def run():
    cfg=parameters()
    native=np.genfromtxt(RAW/'axis_refill_base_integrals.csv',delimiter=',',names=True)
    t=native['time_s']
    expected=cfg['residual_ml']+cfg['refill_ml_s']*(t+.05*np.expm1(-t/.05))
    if not np.allclose(native['water_m3']*1e6,expected,rtol=1e-8,atol=1e-6):
        raise ValueError('Refill CFD exports and configured startup volume trajectory disagree')
    if len(set(OBS))!=6 or not all(np.any(np.isclose(t,obs)) for obs in OBS):
        raise ValueError('Refill needs all three training and three separate holdout sample times')
    truth={k:targets(k) for k in ('base','coarse_full','tight_full')}
    coarse=list(np.linspace(.02,1.20,9))+[DEFAULT[0]]
    spread=[.03,.06,.09,.12,.15,.18]
    train=truth['base'][:3,:2]
    jobs=[(float(a),float(b),train,'coarse') for a in coarse for b in spread]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(training,jobs))
        best=min(rows,key=lambda x:x['train_rmse'])
        a,b=best['return_strength'],best['jet_spread']
        A=np.unique(np.clip(np.linspace(a-.1475,a+.1475,7),.02,1.20))
        B=np.unique(np.clip(np.linspace(b-.03,b+.03,7),.03,.18))
        existing={(round(r['return_strength'],8),round(r['jet_spread'],8)) for r in rows}
        jobs=[(float(i),float(j),train,'local') for i in A for j in B if (round(i,8),round(j,8)) not in existing]
        rows+=list(pool.map(training,jobs))
    save_csv('transport_fit_search.csv',rows)
    best=min(rows,key=lambda x:x['train_rmse'])
    pair=best['return_strength'],best['jet_spread']
    predictions,records,errors={},{},[]
    for grid in [(32,88),(60,164)]:
        for name,coef in [('default',DEFAULT),('fitted',pair)]:
            p=simulate(*coef,grid,OBS)
            predictions[grid,name]=p
            records[f'{name}_{grid[0]}x{grid[1]}']=p
            for case,ref in truth.items():
                for phase,idx in [('train',slice(0,3)),('holdout',slice(3,None))]:
                    dif=p[idx,:2]-ref[idx,:2]
                    errors.append(dict(model=name,nr=grid[0],nz=grid[1],cfd_case=case,phase=phase,
                        cdf_rmse=float(np.sqrt(np.mean(dif**2))),cdf_max_abs=float(abs(dif).max())))
    save_csv('transport_fit_errors.csv',errors)
    for case,obs in truth.items():
        records['COMSOL_'+case]=obs
    show=[]
    for name,p in records.items():
        for t,y in zip(OBS,p):
            show.append(dict(source=name,time_s=t,split='train' if t in TRAIN else 'holdout',
                cdf30=y[0],cdf70=y[1],bottom20=y[2],core_w_m_s=y[3],outer_w_m_s=y[4]))
    save_csv('transport_fit_profiles.csv',show)
    grid=(60,164)
    def holdout_rmse(name,case):
        return float(np.sqrt(np.mean((predictions[grid,name][3:,:2]-truth[case][3:,:2])**2)))
    ratios={case:holdout_rmse('fitted',case)/holdout_rmse('default',case) for case in truth}
    per_time=lambda name:np.sqrt(np.mean((predictions[grid,name][3:,:2]-truth['base'][3:,:2])**2,axis=1))
    clear=bool(max(ratios['base'],ratios['coarse_full'])<.75 and np.all(per_time('fitted')<per_time('default')))
    summary=dict(train_times_s=TRAIN,holdout_times_s=HOLD,search_cases=len(rows),optimal_parameters=pair,
                 ranges=dict(return_strength=[.02,1.20],jet_spread=[.03,.18]),holdout_error_ratios=ratios,
                 holdout_passed=clear,conditional_period_results=[])
    if clear:
        for grid in ((60,164),(108,296)):
            summary['conditional_period_results'].append(conditional_case(parameters(),pair,grid))
    (OUT/'transport_fit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.4),layout='constrained')
    for j,(stat,title) in enumerate([('cdf30','Mass below 30% of local depth'),
                                    ('cdf70','Mass below 70% of local depth'),('bottom20','Mass below 20% of local depth')]):
        ax=axes[j]
        for name,col,label in [('COMSOL_base',BLUE,'COMSOL'),('default_60x164','#555555','Baseline FV'),
                               ('fitted_60x164',RED,'Fitted FV')]:
            rr=[r for r in show if r['source']==name]
            ax.plot([r['time_s'] for r in rr],[r[stat] for r in rr],color=col,marker='o',markersize=3,label=label)
        ax.axvspan(0,2.,color='#eff2f4',alpha=.75,zorder=-1)
        ax.set(xlabel='Seconds from start of refill',ylabel='Fraction of current original-water mass',title=title)
        if j==0: ax.legend()
    save(fig,'transport_fit')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    run()
