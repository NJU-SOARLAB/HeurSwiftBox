"""Quantize the detector with shared scales and covariance-aware rounding."""
import argparse
import numpy as np
from verify import WORK,features,dataset,predict,assess
from threadpoolctl import threadpool_limits

# First 160 coefficients form a 4 by 4 template with 10 channels per block.
group=np.r_[np.arange(160)%10,10+np.arange(12)]
DEN=16384.
def moments():
    z=np.concatenate([np.load(WORK/(n+'.npz'))['x'][::31] for n in ('lfit','lhard')]).astype('f')
    m=z.mean(0,dtype=np.float64)
    z-=m
    cov=(z.T@z)/len(z)
    G=cov.astype(np.float64)
    G.flat[::173]+=np.diag(cov)*.05+1.e-6
    return m,G

def compress(raw,low,high,mu,cov):
    w=raw['W'].astype(np.float64)
    sigma=np.array([np.sqrt(np.mean(w[g==group]**2)) for g in range(22)])
    scale=sigma*(1.85/high**.65)
    def project(v):return np.maximum(1,np.round(np.sqrt(v.clip(min=1.e-8)*DEN))).clip(1,89)
    def codes(v):return np.rint(v).clip(low,high)
    unit=project(scale)
    step=(unit[group,None]**2)/DEN
    coeff=codes(w/step)
    rng=np.random.default_rng(1275)
    best=None
    for it in range(23):
        s=unit**2/DEN;step=s[group,None]
        wq=coeff*step
        error=cov@(w-wq)
        for i in rng.permutation(len(w)):
            row=codes((wq[i]+error[i]/cov[i,i])/step[i])
            shift=(row-coeff[i])*step[i]
            error-=cov[:,i,None]*shift
            wq[i]+=shift
            coeff[i]=row
        loss=float(np.mean(np.sum((w-wq)*error,axis=0)))
        if best is None or loss<best[0]:
            best=loss,unit.copy(),coeff.copy()
        # Refit the few shared scales against activation error.
        A=np.eye(22)[group].T[:,:,None]*coeff[None]
        bases=A.reshape(22,-1)
        gram=bases@np.asarray(cov@A).reshape(22,-1).T
        target=bases@(cov@w).ravel()
        unit=project(np.linalg.solve(gram+1.e-8*np.eye(22),target))
    loss,unit,coeff=best
    q=coeff*unit[group,None]**2/DEN
    bias=np.rint((mu@(w-q)+raw['b'])*DEN).clip(-4050,4049)
    return dict(W=q.astype('f'),b=(bias/DEN).astype('f'),unit=unit.astype(int),coeff=coeff.astype(int),bias=bias.astype(int),rmse=loss**.5)

def infer(z,mat,bias,offset,norm):
    scores=np.empty((len(z),20),'f')
    ids=np.empty((len(z),20),'i')
    for start in range(0,len(z),64):
        sl=slice(start,start+64);x=z[sl]
        raw=x.reshape(-1,172)@mat+bias
        if norm=='abs':raw=raw/(offset+np.abs(raw).mean(1,keepdims=True))
        elif norm=='sq':raw=raw/np.sqrt(offset**2+np.mean(raw**2,1,keepdims=True))
        elif norm=='cut':raw=raw/(offset+np.maximum(0,-raw).mean(1,keepdims=True))
        raw=raw.reshape(len(x),-1,20)
        scores[sl]=raw.max(1)
        ids[sl]=raw.argmax(1)
    return ids,scores

def run(cfg):
    images=dataset('dev')
    z=features('dev')
    with threadpool_limits(6):
        mu,G=moments()
        raw=np.load(WORK/(cfg.source+'.npz'))
        for level in cfg.levels:
            mat=compress(raw,-(level//2),(level-1)//2,mu,G)
            np.savez(WORK/f'{cfg.source}-q{level}.npz',**mat)
            print('level',level,'RMSE',round(mat["rmse"],5),'scales',mat['unit'],flush=True)
            for norm in cfg.norm:
                for offset in cfg.offset:
                    print(level,norm,offset,flush=True,end=' ')
                    ids,s=infer(z,mat["W"],mat["b"],offset,norm)
                    assess(images,ids,s)
                    if norm=='none':break

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='l2')
    p.add_argument('--levels',type=int,nargs='+',default=[3,4,9])
    p.add_argument('--norm',nargs='+',default=['abs','sq'])
    p.add_argument('--offset',type=float,nargs='+',default=[.025,.075])
    run(p.parse_args())
