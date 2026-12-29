from pathlib import Path
import bz2,gzip,os,subprocess,zipfile
import numpy as np
from PIL import Image
root=Path(os.getenv('DATA',Path(__file__).resolve().parents[1]/'data'))
def mnist(which):
    def read(n,offset):
        p=root/(which+'-'+n+'.gz')
        return np.frombuffer(gzip.open(p).read(),np.uint8,offset=offset)
    return read('images-idx3-ubyte',16).reshape(-1,28,28),read('labels-idx1-ubyte',8)

def center(img):
    # Match the drawing pad: scale to a 20px box and center the mass.
    src=Image.fromarray(img)
    region=Image.fromarray((img>25).astype('uint8')).getbbox()
    src=src.crop(region)
    z=20/max(src.size)
    a=np.asarray(src.resize(tuple(max(1,round(s*z)) for s in src.size),Image.Resampling.BILINEAR))
    yy,xx=np.indices(a.shape)
    x,y=[round(13.5-(v*a).sum()/float(a.sum())) for v in [xx,yy]]
    out=Image.new('L',(28,28))
    out.paste(Image.fromarray(a),(x,y))
    return np.asarray(out)

def usps(test):
    with bz2.open(root/('usps.t.bz2' if test else 'usps.bz2'),'rt') as f:
        a=np.array([[float(t.split(':')[-1]) for t in row.split()] for row in f])
    imgs=np.round((a[:,1:]+1)*127.5).clip(0,255).astype('uint8').reshape(-1,16,16)
    return np.stack([center(x) for x in imgs]),a[:,0].astype(int)-1

def uci(which):
    with zipfile.ZipFile(root/'optdigits.zip') as f:
        raw=subprocess.check_output(['gzip','-dc'],input=f.read('optdigits-orig.'+which+'.Z'))
    a=raw.splitlines()[21:]
    assert len(a)%33==0
    x=np.frombuffer(b''.join(line for line in a if len(line)==32),np.uint8).reshape(-1,32,32)
    return np.stack([center((im-48)*255) for im in x]),np.array(list(map(int,a[32::33])))

def load(test):
    if test:return [mnist('t10k'),usps(True),uci('windep')]
    def split(pair,n):
        x,y=pair
        order=np.random.default_rng(742).permutation(len(x))
        return [(x[i],y[i]) for i in [order[n:],order[:n]]]
    m,v=split(mnist('train'),6000)
    u,w=split(usps(False),1000)
    o=tuple(map(np.concatenate,zip(uci('tra'),uci('wdep'))))
    return [m,u,o],[v,w,uci('cv')]

def fmap(x):
    d=np.stack(np.gradient(x.astype(float),axis=(1,2)),axis=1)
    dd=np.stack(np.gradient(d,axis=(1,2,3)),axis=1)
    a=np.fft.irfftn(x[:,None,None]*dd,axes=(1,2,3,4))
    return a.transpose(0,4,3,2,1)[:,:4,:3].reshape(len(x),-1)[:,:57].copy()

def extract(x):
    return np.vstack([fmap(x[i:i+160]) for i in range(0,len(x),160)])

orig=Path(__file__).with_name('original.py').read_bytes().split(b'"')[1]
def weights(s):
    return (np.frombuffer(s,np.uint8).astype(np.int64)**np.c_[11:21]).T/2.**63

if __name__=='__main__':
    train,valid=load(False)
    for groups,key in [(valid,'valid'),(train,'train')]:
        items={}
        for i,(x,y) in enumerate(groups):
            f=extract(x)
            print(key,i,len(x),((f@weights(orig)).argmin(1)==y).mean(),flush=True)
            items[f'f{i}']=f
            items[f'y{i}']=y
        np.savez(root/(key+'.npz'),**items)
