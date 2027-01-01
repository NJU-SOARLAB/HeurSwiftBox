"""Export the complete detector. The table contains the only trained data."""
import argparse,re
from pathlib import Path
import numpy as np
from train import WORK,HERE,ROOT,options
from emit import minify,literal

def program(values,fixed=False):
    # Find a cost-effective affine byte encoding. Account for the literal
    # AND each instruction that restores the unsigned coefficients.
    a=np.arange(1,256,2,dtype=np.int32)
    inv=np.array([pow(int(i),-1,256) for i in a])
    items=np.asarray(values,np.int32)
    v=(items[None,None,:]-np.arange(256)[:,None])*inv[:,None,None]%256
    costs=((v<32)|(v>126)).sum(2)*3+((v==34)|(v==92)).sum(2)
    candidates=[]
    for ai,bi in zip(*np.where(costs<=costs.min()+10)):
        restore=f'for(j=60;j--;)z[j]=z[j]*{a[ai]}+{bi};'
        if a[ai]==1:restore=f'for(j=60;j--;)z[j]+={bi};'
        if bi==0 and a[ai]==1: restore=''
        table=literal(v[ai,bi].tolist()).replace("??","?\\?")
        candidates.append((len(table)+len(restore),restore,table))
    _,decoder,table=min(candidates)
    text="""
        B z[]="@PARAM@";
        @RESTORE@
        for(c=0;c<60;c+=3){
          s=0;
          for(j=16;j--;){
            k=(j+(j&12))*6;
            b=a[z[c+1]+k]-a[z[c+2]+k];
            if(b>=s)s=b,m=j;
          }
          g=z[c];
          for(j=2;j--;){
            k=10+4*(m%4); b=g%16+1;
            float t=(j?w:h)/32.f;
            *o++=(k>b?k-b:0)*t;
            o[1]=(k+b<32?k+b:32)*t;
            m/=4;g/=16;
          }
          o+=2;*o++=s/255.f;
        }
        """.replace('@PARAM@',table).replace('@RESTORE@',decoder)
    src=Path(HERE/'body.c.in').read_text().replace('@OUTPUT@',text)
    src=re.sub(r'(?m)^\s*//.*$','',src)
    src=src.replace('typedef float F;','').replace('F*o','float*o')
    if fixed:
        src=src.replace('B*i,int w,int h,','B*i,')
        src=src.replace(',S=w<320?320:w,T=h<320?320:h','').replace('n[64]={0},','')
        src=src.replace('n[k]++;','').replace('p=y*h/T;r=x*w/S;','p=y;r=x;')
        src=src.replace('x*8/S','x/71').replace('y*8/T','y/40')
        src=src.replace('y<T','y<320').replace('x<S','x<568').replace('p*w+r','p*568+r').replace('1-4*w','-2271')
        src=src.replace('n[j/6]','2840').replace('(j?w:h)/32.f','j?17.75f:10')
        src=src.replace("x,y,j,k,m=0,s,b,c,g,p,r,u,v","j=181760,k,m=0,s,b,c,g,u,v")
        src=src.replace("for(y=0;y<320;y++)for(x=0;x<568;x++){","for(;j--;){")
        src=src.replace("k=y/40*8+x/71;","k=j/22720*8+j%568/71;")
        src=src.replace("p=y;r=x;","").replace("(p*568+r)*4","j*4")
        src=src.replace("u=r?","u=j%568?").replace("v=p?","v=j>=568?")
    return minify(src)

def select(quality,frac):
    rules=[]
    taps=options()
    for arr in quality:
        score=(1-frac)*arr[:,:,0]+frac*arr[:,:,1]
        k,shape=np.unravel_index(score.argmax(),score.shape)
        a,b=map(int,taps[k])
        rules.extend([int(shape),a%64*6+a//64,b%64*6+b//64])
    return rules

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixed',action='store_true')
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--out',type=Path,default=ROOT/'build/byte.c')
    opts=p.parse_args()
    params=select(np.load(WORK/'byte-metric.npy',mmap_mode='r'),opts.fraction)
    s=program(params,opts.fixed)
    print('wrote',len(s),'bytes',opts.out)
    opts.out.write_bytes(s.encode('ascii'))
