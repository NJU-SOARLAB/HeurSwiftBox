"""Training windows for the self-contained C program."""
import sys,ctypes as C
import numpy as np
import cv2
import time
from concurrent.futures import ThreadPoolExecutor
from materialize import ROOT,BUILD
sys.path.insert(0,str(ROOT/'training'))
from data import dataset, NAMES, WORK, iou

cv2.setNumThreads(1)
def load(path):
    run=C.CDLL(str(path)).d
    run.restype=None
    run.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p]
    return run

def space():
    return np.array([(x,y,x+4*a,y+4*b) for a in range(1,7) for b in range(1,7) for y in range(12%b,25-4*b,b) for x in range(12%a,25-4*a,a)],np.float32)

def collect(split,tag,negatives=69,positives=6,flip=False,jobs=10,hard=None):
    run=load(BUILD/'litefeatures.so')
    anchors=space()
    photos=dataset(split)
    def extract(item):
        idx,photo=item
        use_flip=flip if hard is None else idx%2==0
        pix=cv2.cvtColor(photo.pixels(use_flip),cv2.COLOR_BGR2RGBA)
        a=np.empty((len(anchors),176),np.float32)
        run(pix.ctypes.data,photo.width,photo.height,a.ctypes.data)
        if idx<5:
            np.testing.assert_array_equal(a[:,:4],anchors)
            assert np.isfinite(a).all()
        gt=photo.boxes(use_flip)
        gt=gt[gt[:,5]==0]
        gt[:,:4]*=np.array([24/photo.width,24/photo.height]*2)
        matches=iou(a,gt)
        best=matches.max(1,initial=0)
        labels=np.full(len(a),-1,np.float32)
        if len(gt):
            labels=gt[matches.argmax(1),4]
        rng=np.random.default_rng(idx+131*use_flip)
        if hard is None:
            # The anchor lattice contains many more small boxes. Cover both
            # uniformly sampled proposals and uniform samples across scales.
            m=anchors[:,2:4]-anchors[:,:2]
            prob=m.prod(axis=1)**1.15
            p=rng.choice(len(a),size=negatives,replace=False,p=prob/prob.sum())
            q=rng.choice(len(a),size=negatives//3,replace=False)
            ix=[p,q]
            for j in range(len(gt)):
                ranked=np.argsort(-matches[:,j])
                ix.append(ranked[:positives])
        else:
            mat,inter=hard
            scores=a[:,4:]@mat+inter
            bg=np.flatnonzero(best<.39)
            order=bg[np.argsort(-scores[bg].max(1))]
            ix=[order[:negatives]]
            for j in range(len(gt)):
                subset=np.flatnonzero(matches[:,j]>.55)
                choice=np.argsort(scores[subset,int(gt[j,4])])
                ix.append(subset[choice[:positives]])
        ix=np.unique(np.concatenate(ix))
        row=np.zeros((len(ix),6),np.float32)
        row[:,:4]=a[ix,:4]
        row[:,4]=labels[ix]
        row[:,5]=best[ix]
        return a[ix,4:].astype(np.float16),row,int((matches.max(0,initial=0)>.5).sum()),len(gt)
    t=time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        results=list(pool.map(extract,enumerate(photos)))
    x=np.concatenate([z[0] for z in results]); y=np.concatenate([z[1] for z in results])
    np.savez(WORK/(tag+'.npz'),x=x,t=y)
    print(tag,len(photos),len(anchors),x.shape,'coverage',sum(v[2] for v in results)/sum(v[3] for v in results),'seconds',round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    collect('fit','lfit')
    collect('fit','lflip',flip=True)
