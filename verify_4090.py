"""Read-only inventory by default. GPU jobs require an explicit mode."""
import argparse, ast, hashlib, importlib, json, math, os, shutil, subprocess, sys
from datetime import datetime
from pathlib import Path
from full_eval import SCENES, commands
from metrics import average, pairs

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "data"

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def config(path):
    check(path.stat().st_size < 1000000, "Oversized config")
    node = ast.parse(path.read_text(encoding="utf8").strip(), mode="eval").body
    check(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id == "Namespace" and not node.args, "Unknown format")
    keys = "source_path images resolution eval white_background iterations sh_degree use_neural_appearance use_refinement_net detect_near_objects"
    return {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg in keys.split()}

def inventory(root):
    check(root.is_dir(), "Missing data directory: " + str(root))
    result = dict(scenes=[], configs={}, artifacts=[], errors=[])
    def error(e):
        result["errors"].append(str(e))
    for folder, dirs, files in os.walk(root, onerror=error):
        p = Path(folder)
        rel = p.relative_to(root)
        dirs[:] = sorted(d for d in dirs if d.lower() not in
            ("renders","gt","images","images_2","images_4","images_8","sparse",".git","__pycache__")
            and not d.startswith("verify-") and len(rel.parts)<8)
        if (p/"sparse"/"0").is_dir():
            result["scenes"].append(dict(path=str(p), rgb=[d for d in
                ("images","images_2","images_4","images_8") if (p/d).is_dir()]))
        if "cfg_args" in files:
            try:
                result["configs"][str(rel)] = config(p/"cfg_args")
            except Exception as e:
                error(str(rel)+" "+str(e))
        for f in files:
            if f in ("point_cloud.ply","results.json","per_view.json","run.json","cameras.json") or f.endswith((".pt",".pth",".ckpt",".log")) or f.startswith("events.out"):
                result["artifacts"].append(str(rel/f))
    return result

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()

def split(run):
    a,b = run["train"],run["test"]
    names = sorted(v[0] for v in a+b)
    check(a and b and len(names)==len(set(names)), "Empty or duplicate views")
    check(sorted(v[0] for v in b)==names[::8], "Incorrect holdout")
    check(all(w>0 and h>0 for _,w,h in a+b), "Bad resolution")
    return {n:(w,h) for n,w,h in b}

def verify(dest, preset, steps, rgb):
    from PIL import Image
    run = read(dest/"run.json")
    dims = split(run)
    opt = run["optimization"]
    check(run["model"]["eval"] and run["model"]["images"]==rgb and opt["iterations"]==steps, "Settings")
    flags = (opt["detect_near_objects"],opt["use_neural_appearance"],opt["use_refinement_net"])
    expected = {"baseline":(False,False,False),"no_refinement":(True,True,False),
                "no_appearance":(True,False,True)}.get(preset,(True,True,True))
    check(flags==expected and not opt["decode_rgb"], "Preset")
    mode = preset if preset in ("preclip","routed") else "raw"
    check(opt["aux_mode"] == mode and opt["refinement_weight"] == .1 and
          opt["warmup_iterations"] == 1000, "Auxiliary protocol")
    if preset=="no_penalty":
        check(opt["near_depth_smooth_weight"]==0, "Penalty still active")
    state = dest/"point_cloud"/("iteration_%d"%steps)
    for f in ["point_cloud.ply","inference.pt"]:
        check((state/f).stat().st_size>0, f)
    out = dest/"test"/("ours_%d"%steps)
    views = read(out/"views.json")
    check(sorted(views.values())==sorted(dims), "Wrong test cameras")
    per = read(out/"per_view.json")
    check(pairs(out)==sorted(per), "Missing scores")
    scores = read(out/"results.json")
    for k,v in average(list(per.values())).items():
        check(math.isfinite(v) and math.isclose(v,scores[k],abs_tol=1e-7), k)
    targets = {}
    for f,n in views.items():
        for kind in ("gt","renders"):
            with Image.open(out/kind/f) as im:
                check(im.size==dims[n], "Wrong image size")
        targets[n] = digest(out/"gt"/f)
    summary = dict(scores=scores, train=len(run["train"]), test=len(dims),
                   sizes=sorted(set(dims.values())))
    if flags[2]:
        rows = read(out/"float_pairs.json")
        check(set(rows)==set(dims), "Missing float pairs")
        for r in rows.values():
            check(all(math.isfinite(v) for v in r.values()) and 0<=r["max_change"]<=.100001
                  and 0<=r["B_tau"]<=r["B_interval"]+1e-6 and 0<=r["B_interval"]<=r["refined_mse"]+1e-6, "Bound")
        summary["mean_float_mse_change_refined_minus_raw"] = sum(
            r["refined_mse"]-r["raw_mse"] for r in rows.values())/len(rows)
    return summary, (run["train"],run["test"],targets,run["seed"])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DEFAULT)
    p.add_argument("--mode",choices=["audit","smoke","warmup","formal"],default="audit")
    p.add_argument("--scene",default="bicycle")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--source",type=Path)
    args = p.parse_args()
    dest = HERE.parent/("verify-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    dest.mkdir()
    print(dest,flush=True)
    report = dict(mode=args.mode,python=sys.version,status="incomplete",results={})
    try:
        code = {f.relative_to(HERE).as_posix():digest(f) for folder in
                ("", "utils", "scene", "arguments", "gaussian_renderer")
                for f in (HERE/folder).glob("*.py")}
        dump(dest/"code_sha256.json",code)
        root = args.source.resolve().parent if args.source else args.data.resolve()
        inv = inventory(root)
        dump(dest/"inventory.json",inv)
        report["modules"] = {}
        for name in ["torch","torchvision","simple_knn._C","diff_gaussian_rasterization","lpips","plyfile","PIL","numpy","tqdm"]:
            try:
                mod = importlib.import_module(name)
                report["modules"][name] = str(getattr(mod,"__version__","imported"))
                if name=="torch" and mod.cuda.is_available():
                    report.update(gpu=mod.cuda.get_device_name(),cuda=mod.version.cuda)
            except Exception as e:
                report["modules"][name] = "ERROR "+str(e)
        if args.mode=="audit":
            report["status"]="inventory only"
            return
        check("gpu" in report and not any(v.startswith("ERROR") for v in report["modules"].values()),"Check modules and GPU in report.json")
        group = next((g for g in SCENES if args.scene in SCENES[g]),None)
        check(group,"Unknown scene")
        rgb = SCENES[group][args.scene]
        choices = [Path(s["path"]) for s in inv["scenes"] if Path(s["path"]).name.lower()==args.scene and rgb in s["rgb"]]
        if args.source:
            choices = [args.source.resolve()]
        check(len(choices)==1,"Need exactly one scene with "+rgb+"; check inventory or --source")
        src = choices[0]
        check(src.name.lower()==args.scene,"Wrong source name")
        isolated = dest/"input"/args.scene
        for sub in [rgb,"sparse/0"]:
            shutil.copytree(src/sub,isolated/sub)
        dump(dest/"inputs_sha256.json",{str(f.relative_to(isolated)):digest(f) for f in isolated.rglob("*") if f.is_file()})
        steps = {"smoke":20,"warmup":1100,"formal":40000}[args.mode]
        report.update(scene=args.scene,steps=steps,seed=args.seed,dataset=group)
        presets = ["baseline","reference","preclip","routed"]
        if args.mode=="formal":
            presets += ["no_refinement","no_penalty","no_appearance"]
        prior = None
        for preset in presets:
            target = dest/preset/group/args.scene
            for cmd in commands(isolated,rgb,target,preset,steps):
                if cmd[1]=="train.py":
                    cmd.extend(["--seed",str(args.seed)])
                print(cmd,flush=True)
                with (dest/(preset+".log")).open("ab") as log:
                    subprocess.run(cmd,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
            row, signature = verify(target,preset,steps,rgb)
            check(signature[-1]==args.seed,"Incorrect seed")
            check(prior is None or prior==signature,"Different splits, sizes, seeds or target bytes")
            prior = signature
            report["results"][preset] = row
            dump(dest/"report.json",report)
        report["status"]="checks passed for this scene and mode only"
    except Exception as e:
        report["error"]=repr(e)
        raise
    finally:
        dump(dest/"report.json",report)
        print(dest/"report.json")

if __name__=="__main__":
    main()
