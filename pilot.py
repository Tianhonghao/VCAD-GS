"""CPU controlled experiment with a fixed orthographic Gaussian compositor."""
import json, math, statistics
from pathlib import Path
import torch
from networks import RefinementUNet
from utils.loss_utils import ssim
from correction import MODES, TAU, auxiliary

def scene(index):
    g = torch.Generator().manual_seed(101+index)
    n = 40
    xyz = torch.rand(n,3,generator=g)*1.6-.8
    radius = .065+.15*torch.rand(n,generator=g)
    colors = torch.rand(n,3,generator=g)
    y,x = torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,32),indexing="ij")
    weights = []
    for a in torch.linspace(-.6,.6,13):
        u,v,z = xyz.unbind(1)
        order = (-u*a.sin()+z*a.cos()).argsort()
        dist2 = (x-(u*a.cos()+z*a.sin())[:,None,None])**2+(y-v[:,None,None])**2
        alpha = .9*torch.exp(-dist2/(2*radius[:,None,None]**2))
        alpha = alpha[order]
        trans = torch.cat([torch.ones_like(alpha[:1]),(1-alpha[:-1]).cumprod(0)])
        weights.append((alpha*trans)[order.argsort()].flatten(1).T)
    w = torch.stack(weights)
    return w, render(w,colors)

def render(w,colors):
    return (w@colors).transpose(1,2).reshape(-1,3,32,32).contiguous()

def run(w,target,seed,mode):
    torch.manual_seed(seed)
    net = RefinementUNet()
    colors = torch.nn.Parameter(torch.full((40,3),.5))
    optimizer = torch.optim.Adam([dict(params=net.parameters(),lr=.001),
                                  dict(params=[colors],lr=.01)])
    train = [i for i in range(13) if i%3!=0]
    test = [i for i in range(13) if i%3==0]
    rng = torch.Generator().manual_seed(500+seed)
    for step in range(1,101):
        i = train[int(torch.randint(len(train),(1,),generator=rng))]
        raw = render(w[i:i+1],colors)
        gt = target[i:i+1]
        image,delta = net(raw,return_delta=True)
        loss = .8*(image-gt).abs().mean()+.2*(1-ssim(image,gt))
        if step>10:
            loss = loss+.1*auxiliary(raw,delta,gt,mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            colors.clamp_(0,1)
    net.eval()
    with torch.no_grad():
        raw = render(w[test],colors)
        gt = target[test]
        out = net(raw)
        def psnr(t):
            return (-10*(t-gt).square().mean((1,2,3)).clamp_min(1e-12).log10()).tolist()
        return dict(raw=psnr(raw),refined=psnr(out),views=test,
                    floor=(raw.sub(gt).abs()-TAU).relu().square().mean((1,2,3)).tolist())

def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = []
    for j in range(3):
        w,y = scene(j)
        for seed in range(3):
            for mode in MODES:
                scores = run(w,y,seed,mode)
                print(j,seed,mode,statistics.mean(scores["refined"]),flush=True)
                rows.append(dict(scene=j,seed=seed,mode=mode,**scores))
    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for key in ("raw","refined","floor"):
            vals = [statistics.mean(statistics.mean(r[key]) for r in rows
                    if r["mode"]==mode and r["seed"]==seed) for seed in range(3)]
            summary[mode][key] = dict(mean=statistics.mean(vals),sd=statistics.stdev(vals),seeds=vals)
    path = Path("pilot_results.json")
    with path.open("x",encoding="utf8") as f:
        json.dump(dict(torch=str(torch.__version__),summary=summary,rows=rows),f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
