"""One-factor and two-factor scans for the prescribed-transport model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run_simulation'))
from transport_model import Cycle, parameters
from transport_run import save_csv


def solve(task):
    cfg, grid, design, variable, value, second, value2 = task
    local = cfg.copy()
    for key,x in [(variable,value),(second,value2)]:
        if key=='diffusivity_factor':
            local['diffusivity_m2_s'] = cfg['diffusivity_m2_s']*x
        elif key:
            local[key]=x
    cyc=Cycle(local,*grid)
    lam,m,it,e=cyc.mode()
    return dict(design=design,variable=variable,value=value,variable2=second,value2=value2,
                grid_nr=grid[0],grid_nz=grid[1],lambda_max=lam,period_h=cyc.period/3600,
                tau_hours=-cyc.period/3600/np.log(lam),tau_cycles=-1/np.log(lam),
                eigen_residual=e,iterations=it,
                residual_ml=local['residual_ml'],refill_ml_s=local['refill_ml_s'],
                interval_s=local['interval_s'],groove_mm=local['groove_mm'],
                diffusivity_m2_s=local['diffusivity_m2_s'])


def run(workers):
    cfg=parameters()
    grid=(32,88,96,16)
    jobs = [(cfg,grid,'single',k,x,'','') for k,values in cfg['scan'].items()
            if k not in ('tilt_deg','shake') for x in values]
    jobs += [(cfg,grid,'joint','residual_ml',v,'interval_s',t)
             for v in [10,50,200] for t in [600,3600,21600]]
    jobs += [(cfg,grid,'mechanism','diffusivity_factor',0,'',''),
             (cfg,grid,'mechanism','transport_return_strength',0,'','')]
    # Check representative scan changes on the resolution used for the direct trajectory.
    for k in ('residual_ml','refill_ml_s','interval_s','groove_mm','diffusivity_factor'):
        for val in [cfg['scan'][k][0],cfg['scan'][k][-1]]:
            jobs.append((cfg,(60,164,96,16),'refined',k,val,'',''))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(solve,jobs))
    save_csv('transport_sweep.csv',rows)
    print(json.dumps(dict(cases=len(rows),designs=sorted(set(x['design'] for x in rows)))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args().workers)
