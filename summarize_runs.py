"""Aggregate complete, balanced formal runs only. Prints JSON to stdout."""
import argparse,json,statistics
from pathlib import Path
from verify_4090 import read,check,verify,SCENES
from metrics import average

def summarize(dirs,group,scenes,seeds):
    grid={}
    inputs={}
    code=None
    presets=["baseline","reference","no_refinement","no_penalty","no_appearance","preclip","routed"]
    check(len(set(seeds))>=2 and len(seeds)==len(set(seeds)), "Use at least two distinct seeds")
    check(scenes and len(scenes)==len(set(scenes)), "Specify distinct scenes")
    for path in dirs:
        r=read(path/"report.json")
        check(r["mode"]=="formal" and r["steps"]==40000 and r["dataset"]==group and
              r["status"]=="checks passed for this scene and mode only","Incomplete or wrong run")
        n,s=r["scene"],r["seed"]
        check(n in scenes and s in seeds and (n,s) not in grid,"Unexpected or duplicate run")
        current=read(path/"code_sha256.json")
        check(current and (code is None or current==code),"Changed Python sources")
        code=current
        hashes=read(path/"inputs_sha256.json")
        check(hashes and inputs.setdefault(n,hashes)==hashes,"Changed input between seeds")
        grid[n,s]={}
        prev=None
        for p in presets:
            row,key=verify(path/p/group/n,p,40000,SCENES[group][n])
            check(key[-1]==s and (prev is None or key==prev),"Mismatch across presets")
            prev=key
            grid[n,s][p]=row["scores"]
    check(len(grid)==len(scenes)*len(seeds),"Missing scene/seed pair")
    result={}
    for p in presets:
        rows=[average([grid[n,s][p] for n in scenes]) for s in seeds]
        result[p]=dict(per_seed=dict(zip(seeds,rows)),mean=average(rows),
            sample_sd={k:statistics.stdev(r[k] for r in rows) for k in rows[0]},
            per_scene={n:average([grid[n,s][p] for s in seeds]) for n in scenes})
    return dict(dataset=group,scenes=scenes,seeds=seeds,results=result)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",required=True,choices=SCENES)
    parser.add_argument("--scenes",required=True,nargs="+")
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--runs",required=True,nargs="+",type=Path)
    a=parser.parse_args()
    print(json.dumps(summarize(a.runs,a.dataset,a.scenes,a.seeds),indent=2,allow_nan=False))
