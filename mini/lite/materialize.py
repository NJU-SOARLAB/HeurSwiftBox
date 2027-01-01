"""Build the exact same feature function in training and release configurations."""
from pathlib import Path
import subprocess,os

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BUILD=ROOT/'build'

def render(header='',start='',collect='',finish=''):
    src=(HERE/'body.c.in').read_text()
    for k,s in [('HEADER',header),('START',start),('COLLECT',collect),('FINISH',finish)]:
        src=src.replace('@'+k+'@',s)
    return src

def compile_lib(src,path):
    subprocess.run([os.environ.get('CC','cc'),'-shared','-fPIC','-O3','-std=c11','-ffp-contract=off','-Wall','-Wextra','-fno-math-errno','-o',str(path),'-xc','-'],input=src.encode(),check=True)
if __name__=='__main__':
    BUILD.mkdir(exist_ok=True)
    src=render(collect='*o++=x;*o++=y;*o++=x+4*a;*o++=y+4*b;for(c=0;c<172;c++)*o++=f[c];')
    compile_lib(src,BUILD/'litefeatures.so')
