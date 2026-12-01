"""Independently check the discrete spectrum with matrix-free Arnoldi iteration."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run_simulation'))
from transport_model import Cycle, ROOT, parameters


def main():
    path=ROOT/'results/processed_data'
    base=json.loads((path/'transport_summary.json').read_text())
    cyc=Cycle(parameters(),*[base[k] for k in ['grid_nr','grid_nz','fill_steps','rest_steps']])
    nd=cyc.b.w.size
    op=LinearOperator((nd,nd),matvec=cyc,dtype=float)
    vals,vectors=eigs(op,k=3,which='LM',v0=cyc.b.w,ncv=12,tol=1e-10)
    order=np.argsort(np.abs(vals))[::-1]
    results=[]
    for i in order:
        vec=vectors[:,i]
        applied=op.matvec(vec.real)+1j*op.matvec(vec.imag)
        results.append(dict(real=float(vals[i].real),imag=float(vals[i].imag),
                       residual_L1=float(np.linalg.norm(applied-vals[i]*vec,1)/np.linalg.norm(vals[i]*vec,1))))
    vec=vectors[:,order[0]].real
    vec/=sum(vec)
    with np.load(ROOT/'results/raw_data/transport_fields.npz') as fields:
        other=fields['mode'].ravel()*cyc.b.w
        other/=other.sum()
    result=dict(arnoldi=results, lambda_difference_vs_power=abs(results[0]['real']-base['eigenvalue']),
                mode_mass_L1_difference=float(np.linalg.norm(other-vec,1)))
    (path/'transport_spectrum.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
