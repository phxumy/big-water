"""Axisymmetric prescribed-flow finite-volume model. SI internally except water volume in mL."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[2]


def parameters():
    return json.loads((ROOT / "config/parameters.yaml").read_text(encoding="utf-8-sig"))


def graded(n, linear=0.15):
    x = np.linspace(0., 1., n + 1)
    return linear * x + (1. - linear) * (1. - np.cos(np.pi * x)) / 2.


class Bottle:
    """Volume coordinates q (axial cumulative volume fraction) and a (annular area fraction)."""
    def __init__(self, cfg, nr, nz):
        self.rad, self.high, self.neck, self.depth = [
            cfg[k] * f for k, f in [('diameter_mm', .0005), ('height_mm', .001),
                                    ('neck_mm', .0005), ('groove_mm', .001)]]
        if not (0 < self.neck <= self.rad and 0 <= self.depth < .83 * self.high):
            raise ValueError("Invalid neck/body or bottom-dome dimensions")
        self.nz, self.nr = nz, nr
        self.q, self.a = graded(nz), graded(nr, .24)
        self.dq, self.da = np.diff(self.q), np.diff(self.a)
        self.w = (self.dq[:, None] * self.da).ravel()
        knots = np.array([0, self.depth, .83*self.high, .95*self.high, self.high])
        z = np.unique(np.r_[np.linspace(0, self.high, 20001), knots])
        lo, ro = self.bounds(z)
        area = np.pi * (ro**2 - lo**2)
        v = np.r_[0, np.cumsum(np.diff(z) * (area[1:] + area[:-1]) * .5 * 1e6)]
        self.z, self.v = z, v
        if cfg['volume_ml'] > self.v[-1]:
            raise ValueError(f"Requested fill exceeds geometry capacity {self.v[-1]:.3f} mL")

    def bounds(self, z):
        ro = np.interp(z, [0, .83*self.high, .95*self.high, self.high],
                       [self.rad, self.rad, self.neck, self.neck])
        ri = .85*self.rad*np.sqrt(np.maximum(0., 1.-z/self.depth)) if self.depth else np.zeros_like(z)
        return ri, ro

    def points(self, vol, q, a):
        z = np.interp(vol*q, self.v, self.z)
        ri, ro = self.bounds(z)
        r = np.sqrt(ri[:,None]**2 + a[None,:]*(ro**2-ri**2)[:,None])
        return r, np.broadcast_to(z[:,None], r.shape).copy()

    def edges(self, vol):
        return self.points(vol, self.q, self.a)

    def centers(self, vol):
        return self.points(vol, (self.q[1:]+self.q[:-1])*.5, (self.a[1:]+self.a[:-1])*.5)

    def diffusion(self, vol, diffusivity):
        # Two-point finite-volume closure on curvilinear coordinates. Cross-metric terms omitted.
        rc, zc = self.centers(vol)
        _, ze = self.edges(vol)
        rs, _ = self.points(vol, (self.q[1:]+self.q[:-1])*.5, self.a)
        gr = diffusivity * 2*np.pi*rs[:,1:-1]*np.diff(ze[:,0])[:,None]/np.diff(rc)
        ri, ro = self.bounds(ze[1:-1,0])
        gz = diffusivity*np.pi*(ro**2-ri**2)[:,None]*self.da/np.diff(zc[:,0])[:,None]
        ids = np.arange(len(self.w)).reshape(self.nz,self.nr)
        left = np.r_[ids[:,:-1].ravel(), ids[:-1,:].ravel()]
        right = np.r_[ids[:,1:].ravel(), ids[1:,:].ravel()]
        g = np.r_[gr.ravel(), gz.ravel()]
        return pair_generator(len(self.w), np.r_[left,right], np.r_[right,left],
                              np.r_[g,g]/(self.w[np.r_[left,right]]*vol*1e-6))

    def refill_advection(self, vol, return_strength, spread):
        # Fluxes measured relative to the moving mesh, divided by inlet flow rate.
        # Positive vertical or radial flux points toward larger q or a, respectively.
        _, ze = self.edges(vol)
        z = ze[:,0]
        ri, ro = self.bounds(z)
        # Effective jet area in annular coordinates, referenced to the wet inner edge.
        fraction = np.clip((self.neck + spread*(z[-1]-z))**2 / (ro**2-ri**2), 1e-12, 1.)
        jc = np.minimum(self.a[None,:]/fraction[:,None], 1.)
        g = self.q + return_strength*np.sin(np.pi*self.q)
        g[[0,-1]] = [0.,1.]
        psi = g[:,None]*(jc-self.a)
        fz = -self.q[:,None]*self.da - np.diff(psi,axis=1)
        fr = np.diff(psi,axis=0)
        geom_error = np.max(np.abs(np.diff(fz,axis=0)+np.diff(fr,axis=1)+self.w.reshape(self.nz,self.nr)))
        ids = np.arange(len(self.w)).reshape(self.nz,self.nr)
        low = np.r_[ids[:-1,:].ravel(), ids[:,:-1].ravel()]
        high = np.r_[ids[1:,:].ravel(), ids[:,1:].ravel()]
        f = np.r_[fz[1:-1,:].ravel(), fr[:,1:-1].ravel()]
        donors, receivers = np.where(f>=0, low, high), np.where(f>=0, high, low)
        # Only clean water enters on the top boundary, thus its contribution to old mass is zero.
        return pair_generator(len(self.w), donors, receivers, np.abs(f)/self.w[donors]), float(geom_error)

    def drain(self, start, end):
        src, dst = self.q*start, self.q*end
        overlap = np.maximum(0, np.minimum(dst[1:,None],src[None,1:])
                             -np.maximum(dst[:-1,None],src[None,:-1]))
        prop = overlap/np.diff(src)
        return sparse.kron(sparse.csr_matrix(prop),sparse.eye(self.nr),format='csr')


def pair_generator(n, donors, receivers, rate):
    return sparse.coo_matrix((np.r_[rate,-rate], (np.r_[receivers,donors], np.r_[donors,donors])),
                             shape=(n,n)).tocsc()


@dataclass
class Step:
    kind: str
    label: str
    v0: float
    v1: float
    t0: float
    t1: float
    operator: object
    reps: int = 1

    def run(self, m):
        if self.kind == 'drain':
            return self.operator @ m
        for _ in range(self.reps):
            m = self.operator.solve(m)
        return m


class Cycle:
    def __init__(self, cfg, nr=14, nz=36, fill_steps=48, rest_steps=8):
        self.cfg = cfg
        self.b = Bottle(cfg,nr,nz)
        self.steps, self.geometry_error = [], 0.
        self.v0 = cfg['volume_ml']
        vr, sip, qd, qf, interval = (cfg[k] for k in
            ('residual_ml','sip_ml','drink_ml_s','refill_ml_s','interval_s'))
        if not (0<vr<self.v0 and min(sip,qd,qf,interval)>0 and cfg['diffusivity_m2_s']>=0):
            raise ValueError("Invalid physical inputs")
        self.n_sips = int(np.ceil((self.v0-vr)/sip-1e-12))
        self.period = self.n_sips*interval
        self.id = sparse.eye(len(self.b.w),format='csc')
        self.d = cfg['diffusivity_m2_s']
        now, vol = 0., self.v0
        for k in range(1, self.n_sips+1):
            target = max(vr, self.v0-k*sip)
            dt = (vol-target)/qd
            self.steps.append(Step('drain',f'sip_{k}',vol,target,now,now+dt,self.b.drain(vol,target)))
            self.add_diffusion(f'sip_diffusion_{k}',target,now+dt,now+dt,dt,1)
            now, vol = now+dt, target
            if k<self.n_sips:
                if k*interval < now:
                    raise ValueError("Sip duration exceeds interval")
                self.add_diffusion(f'rest_{k}',vol,now,k*interval,k*interval-now,rest_steps)
                now = k*interval
        levels = np.geomspace(vol,self.v0,fill_steps+1)
        for k,(va,vb) in enumerate(zip(levels[:-1],levels[1:]),1):
            dt = (vb-va)/qf
            adv, err = self.b.refill_advection((va+vb)*.5,cfg.get('transport_return_strength',.70),
                                               cfg.get('transport_jet_spread',.09))
            self.geometry_error = max(self.geometry_error, err)
            diff = self.b.diffusion((va+vb)*.5,self.d)
            solver = splu(self.id-(vb-va)/vb*adv-dt*diff)
            self.steps.append(Step('fill',f'refill_{k}',va,vb,now,now+dt,solver))
            now += dt
        if now>self.period+1e-8:
            raise ValueError("Refill overlaps next scheduled sip")
        self.add_diffusion('cycle_end',self.v0,now,self.period,self.period-now,rest_steps)

    def add_diffusion(self, label, vol, t0, t1, exposure, reps):
        solver = splu(self.id-exposure/reps*self.b.diffusion(vol,self.d))
        self.steps.append(Step('diffusion',label,vol,vol,t0,t1,solver,reps))

    def __call__(self, mass):
        for step in self.steps:
            mass = step.run(mass)
        return mass

    def mode(self, tol=2e-11, maxiter=600):
        mass = self.b.w.copy()
        for i in range(1,maxiter+1):
            nxt = self(mass)
            lam = nxt.sum()
            if lam<=0:
                raise ArithmeticError("Vanishing operator action")
            normed = nxt/lam
            delta = np.linalg.norm(mass-normed,1)
            mass = normed
            if delta < tol:
                break
        test = self(mass)
        lam = float(test.sum())
        residual = float(np.linalg.norm(test-lam*mass,1)/lam)
        return lam, mass, i, residual

    def masks(self):
        r,z = self.b.centers(self.v0)
        _,ro = self.b.bounds(z)
        d = self.b.depth
        return {'bottom': z<=.012, 'near_wall': ro-r<=.004,
                'groove': (z<d)&(r>.80*self.b.rad), 'center': (r<.45*self.b.rad)&(z>.012),
                'bulk': (ro-r>.004)&(z>.012)}
