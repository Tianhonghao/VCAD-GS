"""Independently aggregate per-view measurements. No model inference here."""
import csv, json, math, statistics, sys
from pathlib import Path

def check(report):
    modes = ("raw", "preclip", "routed")
    rows = report["rows"]
    grid = {(r["scene"], r["seed"], r["mode"]): r for r in rows}
    if len(grid) != 27 or len(rows) != 27:
        raise ValueError("Expected exactly 27 different runs")
    for row in rows:
        if row["views"] != [0,3,6,9,12]:
            raise ValueError("Unexpected holdout")
        for key in ("raw", "refined", "floor"):
            if len(row[key]) != 5 or not all(math.isfinite(x) and x>=0 for x in row[key]):
                raise ValueError("Invalid measurements")
        for psnr, floor in zip(row["refined"],row["floor"]):
            if 10**(-psnr/10)+1e-8 < floor:
                raise ValueError("Error below theoretical floor")
    for mode in modes:
        for key in ("raw","refined","floor"):
            a = [statistics.mean(v for scene in range(3)
                 for v in grid[scene,seed,mode][key]) for seed in range(3)]
            ref = report["summary"][mode][key]
            if len(ref["seeds"]) != 3 or not all(math.isclose(x,y,abs_tol=1e-12) for x,y in
                    zip(a+[statistics.mean(a),statistics.stdev(a)],ref["seeds"]+[ref["mean"],ref["sd"]])):
                raise ValueError("Inconsistent summary")
    return grid

if __name__ == "__main__":
    grid = check(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["scene","seed","auxiliary","view","raw_psnr","refined_psnr","floor"])
    for k,r in sorted(grid.items()):
        for values in zip(r["views"],r["raw"],r["refined"],r["floor"]):
            out.writerow([*k,*values])
