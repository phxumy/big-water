"""Instantaneously mixed WRT reference, including every drinking and refill event."""
from pathlib import Path
import argparse
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[2]
REMOVAL = (0.9, 0.99, 0.999, 0.9999, 0.999999)


def schedule(p):
    """(stage, start, finish, volume_before, volume_after, old_before, old_after).

    Old-water entries are normalized by initial volume, for the *first* cycle.
    """
    full, resid, sip = (float(p[k]) for k in ("volume_ml","residual_ml","sip_ml"))
    if not 0 < resid < full or min(sip, p["interval_s"], p["drink_ml_s"], p["refill_ml_s"]) <= 0:
        raise ValueError("Require positive rates, sip and interval, and 0 < residual < initial.")
    count = math.ceil((full-resid)/sip-1e-12)
    rows = []
    volume = full
    for i in range(count):
        start = i * p["interval_s"]
        left = max(resid,volume-sip)
        end = start + (volume-left)/p["drink_ml_s"]
        rows.append(("drink",start,end,volume,left,volume/full,left/full))
        volume = left
        if i == count-1:
            filled = end + (full-resid)/p["refill_ml_s"]
            rows.append(("refill",end,filled,resid,full,resid/full,resid/full))
            end, volume = filled, full
        next_start = (i+1)*p["interval_s"]
        if next_start < end:
            raise ValueError("The requested drinking/refill durations overlap the next sip.")
        old = left/full
        rows.append(("rest",end,next_start,volume,volume,old,old))
    return rows


def threshold(rows, target):
    q = rows[-1][-1]
    finished = max(0,math.ceil(math.log(target)/math.log(q)-1e-11)-1)
    scaled = target/q**finished
    for stage,t0,t1,v0,v1,s0,s1 in rows:
        if stage=="drink" and s1-1e-12 <= scaled <= s0+1e-12:
            frac = min(1.,max(0.,(s0-scaled)/(s0-s1)))
            return finished+1, finished*rows[-1][2] + t0 + (t1-t0)*frac
    raise ValueError("Failed to bracket the requested residual fraction")


def write_csv(path, fields, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"config/parameters.yaml")
    args=parser.parse_args()
    p=json.loads(args.config.read_text("utf-8"))
    rows=schedule(p)
    q, period=rows[-1][-1],rows[-1][2]
    dst=ROOT/"results/processed_data"
    dst.mkdir(parents=True,exist_ok=True)
    write_csv(dst/"ideal_cycles.csv",["cycle","time_s","S","V_old_ml"],
              ((n,n*period,q**n,p["volume_ml"]*q**n) for n in range(p["cycles"]+1)))
    series=[(0,"initial",0.,p["volume_ml"],1.,p["volume_ml"])]
    for n in range(p["cycles"]):
        for stage,t0,t1,v0,v1,s0,s1 in rows:
            value=q**n*s1
            series.append((n+1,stage,n*period+t1,v1,value,p["volume_ml"]*value))
    write_csv(dst/"ideal_history.csv",["cycle","stage","time_s","water_ml","S","V_old_ml"],series)
    limits = [(a,*threshold(rows,1-a)) for a in REMOVAL]
    write_csv(dst/"ideal_thresholds.csv",["removed_fraction","cycle_of_crossing","time_s"],limits)
    mean = sum((t1-t0)*(s0+s1)/2 for _,t0,t1,_,_,s0,s1 in rows)/(1-q)
    summary={"cycle_s":period,"survival_factor":q,"mean_exit_s":mean,
             "tail_e_fold_s":-period/math.log(q),"sip_count":sum(r[0]=="drink" for r in rows)}
    (dst/"ideal_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
