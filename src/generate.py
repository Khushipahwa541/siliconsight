"""Generate reproducible, *synthetic* path-level samples; no proprietary PDK."""
from pathlib import Path
import numpy as np
import pandas as pd
from .schema import NAMES

def generate(n_designs=144, per_design=160, seed=1701):
    rng=np.random.default_rng(seed)
    records=[]
    for design in range(n_designs):
        # Shared, hidden design effects make random row splits inappropriate.
        complexity=rng.uniform(-1,1)
        family_clock=rng.uniform(19,52)
        density=rng.uniform(45,78)
        route_style=rng.uniform(-0.2,0.2)
        hidden_delay=rng.normal(0,1.6)
        for _ in range(per_design):
            depth=int(np.clip(rng.normal(15+5*complexity,5),3,30))
            fanout=int(np.clip(rng.lognormal(2.15+0.22*complexity,.6),1,30))
            util=float(np.clip(rng.normal(density,5.5),35,88))
            wire=float(np.clip(rng.lognormal(np.log(1.15)+.25*complexity+.009*(util-60),.65),.1,4.5))
            slew=float(np.clip(.38+.036*fanout+.21*wire+rng.normal(0,.23),.2,3))
            cap=float(np.clip(20+3.0*fanout+9*wire+rng.normal(0,15),15,180))
            clk=float(np.clip(family_clock+rng.normal(0,3.2),15,65))
            volt=float(np.clip(rng.normal(1.84,.085),1.65,2.10))
            tc=float(np.clip(rng.normal(48,30),-20,110))
            vias=int(np.clip(8+9*wire+0.45*(util-55)+rng.normal(0,8),2,70))
            macro=int(rng.random() < np.clip(.1+.14*wire+.12*complexity,.04,.85))
            corner=int(rng.choice([-1,0,1],p=[.27,.46,.27])) # FF, TT, SS
            # A deliberately approximate surrogate generator, NOT an STA engine.
            pvt=(1.8/volt)**1.55*(1+.0023*(tc-25))*(1+.15*corner)
            gate=(.82*depth + .085*depth*np.log1p(fanout)+.019*cap+.85*slew)*pvt
            congestion=max(util-62,0)/26
            route=(1.1*wire + .53*wire**2 + .053*vias + 1.45*macro)*(1+congestion**1.7+route_style)
            setup_clock=1.35+.23*macro+.018*max(util-65,0)
            residual=rng.normal(0,2.6)+hidden_delay
            slack=clk-gate-route-setup_clock-residual
            records.append([f"D{design:03d}",depth,fanout,wire,util,slew,cap,clk,volt,tc,vias,macro,corner,slack,int(slack<0)])
    return pd.DataFrame(records,columns=["design_id"]+NAMES+["slack_ns","violation"])

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    out=root/"data"/"synthetic_paths.csv.gz"
    out.parent.mkdir(exist_ok=True)
    generate().to_csv(out,index=False,compression={"method":"gzip","mtime":0})
    print(f"Generated {out}")
