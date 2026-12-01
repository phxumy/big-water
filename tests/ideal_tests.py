import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"models/analytical"))
from ideal import schedule, threshold


class IdealSchedule(unittest.TestCase):
    def setUp(self):
        self.p=json.loads((ROOT/"config/parameters.yaml").read_text("utf-8"))
        self.p.update(volume_ml=2000,residual_ml=100,sip_ml=200,drink_ml_s=20,
                      refill_ml_s=150,interval_s=3600)

    def test_short_sip_and_clock(self):
        rows=schedule(self.p)
        drinks=[r for r in rows if r[0]=="drink"]
        self.assertEqual([r[3]-r[4] for r in drinks],[200]*9+[100])
        self.assertEqual(rows[-1][2],36000)
        self.assertAlmostEqual(threshold(rows,0.1)[1],8*3600+10)
        self.assertEqual(threshold(rows,0.05),(1,9*3600+5))
        self.assertAlmostEqual(threshold(rows,1e-6)[1],48*3600+4)

    def test_refill_conserves_old_water(self):
        rows=schedule(self.p)
        for left,right in zip(rows,rows[1:]):
            self.assertEqual(left[2],right[1])
            self.assertEqual(left[-1],right[-2])
        refill=next(row for row in rows if row[0]=="refill")
        self.assertEqual(refill[-1],refill[-2])


if __name__=="__main__":
    unittest.main()
