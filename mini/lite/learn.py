"""Alternate analytic least squares and interval projection, then mine false positives."""
import argparse
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from cache import ROOT,WORK,collect
import margin

def fit(tag,inputs,cfg):
    features=[]; targets=[]; weights=[]
    for part in inputs:
        key,weight=part.split(':')
        a=np.load(WORK/(key+'.npz'))
        features.append(a['x'])
        targets.append(a['t'])
        weights.append(np.full(len(targets[-1]),float(weight),'f'))
    x=np.concatenate(features); t=np.concatenate(targets)
    del features,targets
    y,w=margin.output(t,cfg)
    w*=np.concatenate(weights)
    for step,(mat,bias) in margin.fit(x,y,w,cfg):
        np.savez(WORK/(tag+'.npz'),W=mat,b=bias)
    return mat,bias

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='l1')
    parser.add_argument('--base',nargs='+',default=['lfit:1','lflip:1'])
    parser.add_argument('--low',type=float,default=.57)
    parser.add_argument('--ignore',type=float,default=.42)
    parser.add_argument('--bg',type=float,default=.55)
    parser.add_argument('--lam',type=float,default=.055)
    parser.add_argument('--power',type=float,default=.45)
    parser.add_argument('--rounds',type=int,nargs='+',default=[40])
    parser.add_argument('--mine',action='store_true')
    parser.set_defaults(root=1.,geom=1.,global_gain=1.,local_gain=1.,scale_weight=0.)
    cfg=parser.parse_args()
    coef,base=fit(cfg.tag,cfg.base,cfg)
    if cfg.mine:
        collect('fit','lhard',negatives=16,positives=2,hard=(coef,base))
