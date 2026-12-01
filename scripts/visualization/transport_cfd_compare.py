"""Refill-only comparison on an identical startup clock; each geometry retains its own floor."""
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from residence_figures import RAW, DATA, BLUE, RED, save, plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run_simulation'))
from transport_model import Bottle, parameters
from transport_run import save_csv


def fe_samples(nodes,tri):
    # Subdivide for masks that cut cells. The positive three-point rule integrates r*c exactly.
    vert=np.column_stack([nodes[k] for k in ('r_m','z_m','c','u_z_m_s')])[tri]
    v1,v2=vert[:,1,:2]-vert[:,0,:2],vert[:,2,:2]-vert[:,0,:2]
    area=.5*abs(v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0])
    local_rule=(np.ones((3,3))+3*np.eye(3))/6
    refine=4
    def point(i,j):
        return [1-(i+j)/refine,i/refine,j/refine]
    cells=[]
    for i in range(refine):
        for j in range(refine-i):
            cells.append([point(i,j),point(i+1,j),point(i,j+1)])
            if i+j<=refine-2:
                cells.append([point(i+1,j),point(i+1,j+1),point(i,j+1)])
    bary=(local_rule@np.asarray(cells)).reshape(-1,3)
    r,z,c,w=(bary@vert).transpose(2,0,1)
    volume=2*np.pi*r*area[:,None]/len(bary)*1e6
    return r.ravel(),z.ravel(),volume.ravel(),c.ravel(),w.ravel()


def fv_samples(b,vol,m,q_act,strength,spread):
    # Four Gaussian samples per (q,a) cell. m in mL; samples share the cell concentration.
    pos=np.array([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)])
    samples=[]
    c=(m/(vol*b.w)).reshape(b.nz,b.nr)
    for y in pos:
        qq=b.q[:-1]+y*b.dq
        z=np.interp(vol*qq,b.v,b.z)
        ri,ro=b.bounds(z)
        h=np.interp(vol,b.v,b.z)
        section=np.pi*(ro**2-ri**2)
        frac=np.minimum(1.,(b.neck+spread*(h-z))**2/(ro**2-ri**2))
        g=qq+strength*np.sin(np.pi*qq)
        for x in pos:
            a=b.a[:-1]+x*b.da
            rr,zz=b.points(vol,qq,a)
            # Lab-frame flux through horizontal q-surfaces. q*A_mesh cancels the mesh-motion term.
            w=-q_act*1e-6*g[:,None]*((a[None,:]<frac[:,None])/frac[:,None]-1)/section[:,None]
            samples.append((rr.ravel(),zz.ravel(),vol*b.w/4,c.ravel(),w.ravel()))
    return [np.concatenate(x) for x in zip(*samples)]


def metrics(t,label,samples,b,level,profiles,rows):
    r,z,vol,c,w=samples
    if label=='COMSOL':
        btm=b.depth*np.interp(r/b.rad,[0,.36,.56,.70,.84,1],[1,.55,0,.45,0,.15])
        radial=r/b.rad
    else:
        btm=b.depth*np.maximum(0.,1-(r/(.85*b.rad))**2)
        radial=r/b.bounds(z)[1]
    eta=(z-btm)/(level-btm)
    total=vol.sum()
    old=vol@c
    subsets={'all':np.ones(len(r),bool),'core':radial<=.25,'outer':radial>=.75,
             'bottom':eta<=.2,'top':eta>=.8,'outer_bottom':(eta<=.2)&(radial>=.75)}
    for reg,mask in subsets.items():
        v=vol[mask]
        water=v.sum()
        oldreg=v@c[mask]
        rows.append(dict(time_s=t,source=label,region=reg,level_mm=level*1000,
            water_ml=water,old_ml=oldreg,water_fraction=water/total,old_fraction=oldreg/old,
            mean_c=oldreg/water,mean_u_z_m_s=(v@w[mask])/water))
    for k in range(10):
        mask=(eta>=k/10)&(eta<=(k+1)/10) if k==9 else (eta>=k/10)&(eta<(k+1)/10)
        v=vol[mask]
        profiles.append(dict(time_s=t,source=label,column_depth_fraction=(k+.5)/10,water_ml=v.sum(),
                        mean_c=v@c[mask]/v.sum(),mean_u_z_m_s=(v@w[mask])/v.sum()))


def compare():
    cfg=parameters()
    b=Bottle(cfg,60,164)
    strength,spread=cfg.get('transport_return_strength',.70),cfg.get('transport_jet_spread',.09)
    fields=np.genfromtxt(RAW/'axis_refill_base_fields.csv',delimiter=',',names=True)
    tri=np.loadtxt(RAW/'axis_refill_base_triangles.csv',delimiter=',',skiprows=1,dtype=int,ndmin=2)
    native=np.genfromtxt(RAW/'axis_refill_base_integrals.csv',delimiter=',',names=True)
    identity=sparse.eye(len(b.w),format='csc')
    m=cfg['residual_ml']*b.w
    qnom=cfg['refill_ml_s']
    ramp=.05 # AxisRun.py
    def water(t):
        return cfg['residual_ml']+qnom*(t-ramp*(-np.expm1(-t/ramp)))
    prev=0.
    rows,profiles,audit=[],[],[]
    for t in fields['time_s'][fields['node']==0]:
        nodes=np.sort(fields[np.isclose(fields['time_s'],t,rtol=1e-12,atol=1e-14)],order='node')
        assert np.array_equal(nodes['node'],np.arange(len(nodes)))
        vol=water(t)
        native_idx=int(np.argmin(abs(native['time_s']-t)))
        assert abs(native['time_s'][native_idx]-t)<1e-8
        if t>prev:
            # May subdivide an export interval; exact clock and water volume at each frame.
            dlog=np.log(vol/water(prev))
            n=max(1,int(np.ceil(dlog/(np.log(cfg['volume_ml']/cfg['residual_ml'])/96))))
            time=np.linspace(prev,t,n+1)
            for t0,t1 in zip(time[:-1],time[1:]):
                va,vb=water(t0),water(t1)
                adv,_=b.refill_advection((va+vb)/2,strength,spread)
                diff=b.diffusion((va+vb)/2,cfg['diffusivity_m2_s'])
                m=spsolve(identity-(vb-va)/vb*adv-(t1-t0)*diff,m)
        fe=fe_samples(nodes,tri)
        fv=fv_samples(b,vol,m,qnom*(-np.expm1(-t/ramp)),strength,spread)
        hv=np.interp(vol,b.v,b.z)
        metrics(t,'COMSOL',fe,b,nodes['z_m'].max(),profiles,rows)
        metrics(t,'FV',fv,b,hv,profiles,rows)
        audit.append(dict(time_s=t,water_expected_ml=vol,water_native_ml=native['water_m3'][native_idx]*1e6,
            water_triangle_ml=fe[2].sum(),water_fv_ml=fv[2].sum(),old_native_ml=native['old_m3'][native_idx]*1e6,
            old_triangle_ml=fe[2]@fe[3],old_fv_ml=m.sum(),
            fe_c_min=nodes['c'].min(),fe_c_max=nodes['c'].max()))
        prev=t
    if max(abs(row['water_triangle_ml']-row['water_expected_ml']) for row in audit)>.01:
        raise ValueError("CFD exported mesh and prescribed refill volume mismatch")
    for name,data in [('regions',rows),('profiles',profiles),('audit',audit)]:
        save_csv('transport_cfd_compare_'+name+'.csv',data)
    meshes=[]
    for file in sorted(RAW.glob('axis_refill_*_fields.csv')):
        mesh=file.name[len('axis_refill_'):-len('_fields.csv')]
        stage=np.genfromtxt(file,delimiter=',',names=True)
        triangles=np.loadtxt(str(file).replace('_fields.csv','_triangles.csv'),delimiter=',',
                             skiprows=1,dtype=int,ndmin=2)
        times=stage['time_s'][stage['node']==0]
        for t in sorted(set([times[np.argmin(abs(times-1))],times[-1]])):
            nodes=np.sort(stage[np.isclose(stage['time_s'],t,rtol=1e-12,atol=1e-14)],order='node')
            sub=[]
            metrics(t,'COMSOL',fe_samples(nodes,triangles),b,nodes['z_m'].max(),[],sub)
            meshes.extend(dict(case=mesh,**row) for row in sub)
    save_csv('transport_cfd_compare_meshcheck.csv',meshes)
    return rows,profiles,audit


def plot(rows,profiles,audit):
    target=[.2,2.,max(r['time_s'] for r in rows)]
    fig,axes=plt.subplots(2,3,figsize=(10,6.5),layout='constrained')
    for j,t in enumerate(target):
        ax=axes[0,j]
        for label,color in [('COMSOL',BLUE),('FV',RED)]:
            y=[row for row in profiles if row['source']==label and np.isclose(row['time_s'],t)]
            ax.plot([r['mean_c'] for r in y],[r['column_depth_fraction'] for r in y],
                    color=color,label=label,marker='o',markersize=3)
        ax.set(title=f'{t:.2f} s',xlabel='Mean original-water fraction',ylabel='Height above local floor / local depth')
        if j==0: ax.legend()
    for j,(reg,field,axislabel) in enumerate([('bottom','old_fraction','Original mass in bottom fifth (%)'),
                    ('core','mean_u_z_m_s','Mean vertical speed in core (m/s)'),
                    ('outer','mean_u_z_m_s','Mean vertical speed in outer ring (m/s)')]):
        ax=axes[1,j]
        for label,color in [('COMSOL',BLUE),('FV',RED)]:
            rr=[r for r in rows if r['source']==label and r['region']==reg]
            ax.plot([r['time_s'] for r in rr],[r[field]*(100 if j==0 else 1) for r in rr],
                    color=color,label=label,marker='.',markersize=3)
        ax.set(xlabel='Seconds from start of refill',ylabel=axislabel)
        if j>0: ax.axhline(0,color='gray',lw=.6)
    save(fig,'transport_cfd_compare')


if __name__=='__main__':
    plot(*compare())
