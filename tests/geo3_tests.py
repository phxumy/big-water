"""Regression checks for hydrostatic cuts, shared tetrahedral topology and saved 3D solutions."""
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"/"build_geometry"))
from bottle_geometry import volume_fractions, disk, mesh


class BottleMeshTests(unittest.TestCase):
    def test_clip_repeated_altitudes(self):
        for h in np.linspace(0,1,23):
            alt=np.array([[0.,0.,1.,1.],[0.,1.,1.,1.],[0.,0.,0.,1.]])
            expected=[3*h*h-2*h**3,h**3,1-(1-h)**3]
            np.testing.assert_allclose(volume_fractions(h,alt),expected,atol=4e-15)

    def test_clip_distinct_altitudes(self):
        heights=np.array([-.17,.3,.52,.75])
        for h in np.linspace(-.2,.8,29):
            exact=sum(max(h-a,0)**3/np.prod(np.delete(heights-a,j)) for j,a in enumerate(heights))
            self.assertAlmostEqual(volume_fractions(h,heights[None,:])[0],exact,places=12)

    def test_tetrahedra_tile_flat_column(self):
        xy,tri=disk(5); base=np.zeros(len(xy))
        pts,tets,v,z=mesh(xy,tri,base,np.array([0.,.1]),np.array([.02,.02]))
        area=25*np.sin(2*np.pi/25)/2*.02**2
        self.assertAlmostEqual(v.sum(),area*.1,places=15)
        self.assertGreater(np.linalg.det(pts[tets[:,1:]]-pts[tets[:,:1]]).min(),0.)

    def test_saved_liquid_and_tracer_budget(self):
        p=json.loads((ROOT/"config"/"parameters.yaml").read_text())
        target=p["volume_ml"]
        for kind in ["flat","dome","petal"]:
            with (ROOT/f"results/raw_data/geo3_{kind}_comsol.csv").open() as f: rows=list(csv.DictReader(f))
            masses=np.array([float(r["old_ml"]) for r in rows])
            np.testing.assert_allclose([float(r["liquid_ml"]) for r in rows],target,rtol=2e-9)
            self.assertLess(np.ptp(masses)/masses[0],1e-8)
            path=ROOT/f"results/processed_data/geo3_stratified_{kind}_summary.json"
            summary=json.loads(path.read_text())
            self.assertLess(summary["max_relative_cycle_budget_error"],1e-9)
            self.assertTrue(0<summary["lambda_dominant"]<1)


if __name__=="__main__":
    unittest.main()
