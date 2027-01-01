"""Fit the small full-resolution edge detector with the same held-out protocol."""
import argparse,ctypes as C,os,subprocess,sys
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'training'),str(ROOT/'mini')]
from data import WORK,dataset
import time

def labels(photos):
    gt=[]
    for i,photo in enumerate(photos):
        for x,y,X,Y,c,d in photo.gt:
            gt.append((i,x/photo.width,y/photo.height,X/photo.width,Y/photo.height,c,d))
    return np.asarray(sorted(gt,key=lambda q:(q[5],q[0])),np.float32)

def training_input(split):
    cache=WORK/('edge-input-'+split+'.npy')
    images=dataset(split)
    if cache.is_file():return images,np.load(cache)
    src=(HERE/'body.c.in').read_text().replace('F*o','B*o').replace('@OUTPUT@','for(j=384;j--;)o[j%6*64+j/6]=a[j];')
    file=ROOT/'build/byte-cues.so'
    subprocess.run(['cc','-O3','-std=c11','-shared','-fPIC','-xc','-','-o',str(file)],input=src.encode(),check=True)
    d=C.CDLL(str(file)).d
    d.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p];d.restype=None
    def one(im):
        pix=cv2.cvtColor(im.pixels(),cv2.COLOR_BGR2RGBA)
        output=np.empty(384,np.uint8)
        d(pix.ctypes.data,im.width,im.height,output.ctypes.data)
        return output
    with ThreadPoolExecutor(10) as pool:
        x=np.stack(list(pool.map(one,images)))
    np.save(cache,x)
    return images,x

def options():
    offsets=[c*64+y*8+x for c in range(6) for y in range(5) for x in range(5)]
    return np.asarray([(a,b) for a in offsets for b in offsets if a!=b],np.int32)

def train(cfg):
    t0=time.monotonic()
    imgs,pixels=training_input('fit')
    pairs=options()
    print("training",pixels.shape,len(pairs),round(time.monotonic()-t0,2),flush=True)
    ann=labels(imgs)
    file=ROOT/'build/byte-train.so'
    subprocess.run(['c++','-O3','-std=c++17','-fPIC','-fopenmp','-march=native','-shared','-DCHANNELS=6',str(HERE/'search.cpp'),'-o',str(file)],check=True)
    f=C.CDLL(str(file)).search_rules
    f.restype=None
    f.argtypes=[C.c_void_p,C.c_int]*3+[C.c_void_p,C.c_int]
    dest=WORK/'byte-metric.npy'
    m=np.lib.format.open_memmap(dest,dtype='f',mode='w+',shape=(20,len(pairs),256,2))
    f(pixels.ctypes.data,len(pixels),ann.ctypes.data,len(ann),pairs.ctypes.data,len(pairs),m.ctypes.data,cfg.jobs)
    m.flush()
    print('training seconds',round(time.monotonic()-t0,2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=12)
    train(p.parse_args())
