"""A standalone C export. The model is a printable string embedded in the code."""
from pathlib import Path
import argparse,re,sys
import numpy as np
from materialize import HERE,render,compile_lib,ROOT,BUILD
from verify import features,dataset,assess
from cache import WORK,space
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(HERE.parent))
from emit import minify,literal

def values(X,weights,offset,boost):
    boxes=space()
    size=(boxes[:,2:]-boxes[:,:2]).mean(1)/24
    center=np.abs((boxes[:,2:]+boxes[:,:2])/24-1).mean(1)
    extra=boost*(size-.45*center)
    pred=np.empty((len(X),20),'f')
    ids=np.empty(pred.shape,int)
    with threadpool_limits(6):
        for i in range(0,len(X),80):
            sl=slice(i,i+80)
            z=X[sl]
            s=z.reshape(-1,172)@weights['W']+weights['b']
            score=(s/(offset+np.abs(s).mean(1)[:,None])).reshape(len(z),-1,20)
            score+=extra[None,:,None]
            ids[sl]=score.argmax(1)
            pred[sl]=score.max(1)
    return ids,pred

def operating(w,offset,boost):
    imgs=dataset("07train")
    base=features("07train")
    _,s=values(base,w,offset,boost)
    occurrence=np.array([[np.any((im.gt[:,4]==c)&(im.gt[:,5]==0)) for c in range(20)] for im in imgs],np.float32)
    p=np.clip(.65*occurrence.mean(0),.007,.25)
    thresholds=np.array([np.quantile(v,1-q) for v,q in zip(s.T,p)])
    return np.rint(32*(thresholds+.157)).astype(int).clip(0,89)


def payload(w,level,cut):
    cols={3:4,4:3,9:2}[level]
    codes=w["coeff"].T.reshape(20,-1).reshape(-1)+level//2
    codes=np.pad(codes,(0,(-len(codes))%cols))
    assert np.min(codes)>=0 and np.max(codes)<level
    packed=codes.reshape(-1,cols)@(level**np.arange(cols))
    bias=w["bias"]+4050
    buf=np.concatenate([w["unit"],bias//90,bias%90,cut,packed])
    assert np.min(buf)>=0 and np.max(buf)<90
    string=literal(bytes((buf+35).astype('u1'))).replace('??','?\\?')
    return string,cols

def export(w,level,cut,offset,boost):
    code,cols=payload(w,level,cut)
    first=f"""
    char*e="{code}";
    F M[172][20],G[20],s[20];
    for(n=0;n<3440;n++){{
        j=n%172;c=n/172;
        if(n%{cols}==0)k=e[82+n/{cols}]-35;
        p=e[j<160?j%10:j-150]-35;
        M[j][c]=(k%{level}-{level//2})*p*p;
        k/={level};
    }}
    for(c=20;c--;){{
       G[c]=(e[22+c]-35)*90+e[42+c]-4085;
       o[c*5+4]=-999;
    }}
    """
    core=f"""
       for(c=20;c--;)s[c]=G[c];
       for(j=172;j--;)for(c=20;c--;)s[c]+=f[j]*M[j][c];
       r={round(offset*20*16384)};
       for(c=20;c--;)r+=A(s[c]);
       u={boost:g}f*((a+b)/12.f-.675f*(f[162]+f[163]));
       for(c=20;c--;){{
           t=20*s[c]/r+u;F*m=o+5*c;
           if(t>m[4])m[0]=x,m[1]=y,m[2]=x+4*a,m[3]=y+4*b,m[4]=t;
       }}
    """
    last="""
    for(c=20;c--;){
        k=c*5+4;
        for(j=4;j--;)o[c*5+j]*=(j%2?h:w)/24.f;
        r=o[k]-(e[62+c]-35)/32.f;
        o[k]=.5f+.5f*r/(.2f+A(r));
    }
    """
    src=render(start=first,collect=core,finish=last)
    src=re.sub(r'(?m)^\s*//.*$','',src)
    src=minify(src)
    return src


def run(args):
    tag=f"{args.source}-q{args.level}"
    weights=dict(np.load(WORK/(tag+'.npz')))
    shifts=operating(weights,args.offset,args.boost)
    src=export(weights,args.level,shifts,args.offset,args.boost)
    print(tag,len(src),"C source bytes, thresholds",shifts,flush=True)
    out=args.out
    out.write_bytes(src.encode("ascii"))
    compile_lib(src,out.with_suffix(".so"))
    ids,response=values(features('dev'),weights,args.offset,args.boost)
    assess(dataset('dev'),ids,response)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='l2')
    p.add_argument('--level',type=int,choices=(3,4,9),default=3)
    p.add_argument('--offset',type=float,default=.055)
    p.add_argument('--boost',type=float,default=.45)
    p.add_argument('--out',type=Path,default=BUILD/'lite.c')
    run(p.parse_args())
