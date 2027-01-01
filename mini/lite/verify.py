"""Evaluate arbitrary uncompressed templates during development only."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from cache import WORK,ROOT,BUILD,dataset,load,space,NAMES
from data import iou,evaluate
from threadpoolctl import threadpool_limits

def features(split):
    p=WORK/f'lite-scenes-{split}.npy'
    if p.exists():return np.load(p,mmap_mode='r')
    images=dataset(split)
    f=load(BUILD/'litefeatures.so')
    anchor=space()
    def one(im):
        pix=cv2.cvtColor(im.pixels(),cv2.COLOR_BGR2RGBA)
        out=np.empty((len(anchor),176),'f')
        f(pix.ctypes.data,im.width,im.height,out.ctypes.data)
        return out[:,4:].copy()
    out=np.lib.format.open_memmap(p,mode='w+',dtype='f',shape=(len(images),len(anchor),172))
    with ThreadPoolExecutor(10) as pool:
        for i,r in enumerate(pool.map(one,images)):out[i]=r
    out.flush()
    return out

def predict(z,coef,bias):
    scores=np.empty((len(z),20),'f')
    ids=np.empty((len(z),20),'i')
    with threadpool_limits(4):
        for j in range(0,len(z),48):
            ix=slice(j,j+48)
            data=z[ix]
            mat=(data.reshape(-1,172)@coef+bias).reshape(len(data),-1,20)
            ids[ix]=mat.argmax(1)
            scores[ix]=mat.max(1)
    return ids,scores

def assess(images,ids,score,verbose=False):
    boxes=space()[ids]
    raw=[]
    for im,b,z in zip(images,boxes,score):
        b*=np.array([im.width,im.height]*2,'f')/24
        raw.append(np.column_stack((b,np.arange(20),z)))
    a=evaluate(images,raw,verbose=verbose)
    print(f"AP07={a['map07']*100:.3f} AP={a['map']*100:.3f}, rank span",np.round(np.percentile(score,[0,25,50,90,99,100]),3),flush=True)
    return a

if __name__=="__main__":
    images=dataset('dev')
    z=features('dev')
    print(z.shape,flush=True)
    for n in sys.argv[1:]:
        mdl=np.load(WORK/f'{n}.npz')
        print(n,end=' ',flush=True)
        ids,s=predict(z,mdl['W'],mdl['b'])
        assess(images,ids,s)
