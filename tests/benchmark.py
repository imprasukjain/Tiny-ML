"""Rebuild the digit benchmark from the repository root."""
import sys, csv
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
from project import project
sys.path.insert(0, 'search')
from data import load, fmap

cache=Path('.cache')
cache.mkdir(exist_ok=True)
(digits,y),usps,uci=load(True)
keep=np.ones(len(y),dtype=bool)
keep[[np.flatnonzero(y==i)[0] for i in range(10)]]=False
digits,y=digits[keep],y[keep]
assert len(y)==9990 and (y==3).sum()==1009
digit_models={'Model Alpha':'models/alpha.py','Model Beta':'models/beta.py'}
def matrix(path):
    src=Path(path).read_bytes()
    seed=src.split(b'"')[1]
    assert len(src)==154 and len(seed)==57
    return np.array(list(seed),dtype=np.int64)**np.c_[11:21]
weights=[matrix(p) for p in digit_models.values()]
def mnist(x):
    f=project(x)
    return np.column_stack([(f@W.T).argmin(1) for W in weights])

def changes(x):
    a=x.astype(np.float32)
    def clip(b): return np.clip(b,0,255).astype(np.uint8)
    yield 'Original',x
    yield 'Darker ×0.55',clip(a*.55)
    yield 'Brighter +50',clip(a+50)
    for dx in [1,2,4]:
        yield f'Shift right {dx} px',np.pad(x[:,:,:-dx],((0,0),(0,0),(dx,0)),mode='edge')
    yield 'Shift down 2 px',np.pad(x[:,:-2],((0,0),(2,0),(0,0)),mode='edge')
    for angle in [10,20]:
        yield f'Rotate {angle}°',rotate(x,angle,axes=(1,2),reshape=False,mode='nearest',order=1)
    for sd in [1,2]:
        yield f'Blur σ={sd} px',clip(gaussian_filter(a,(0,sd,sd),mode='nearest'))
    for sd in [10,30]:
        yield f'Noise σ={sd}',clip(a+np.random.default_rng(42).normal(0,sd,x.shape))
    yield 'Center blocked',np.where((np.abs(np.arange(x.shape[1])-(x.shape[1]-1)/2)<4)[:,None] &
        (np.abs(np.arange(x.shape[2])-(x.shape[2]-1)/2)<4),0,x).astype(np.uint8)
    yield 'Inverted colors',255-x

def benchmark(dataset,x,target,models,fn):
    rows=[]
    for name,batch in changes(x):
        pred=np.concatenate([fn(batch[i:i+256]) for i in range(0,len(x),256)])
        if name=='Original':
            clean=pred
            if '--verify' in sys.argv:
                batch.tofile('.cache/stress-'+dataset+'.raw')
        for j,model in enumerate(models):
            p=pred[:,j]
            correct=int((p==target).sum())
            if name=='Original':
                if '--verify' in sys.argv:
                    p.astype(np.uint8).tofile('.cache/stress-'+dataset+'-'+model+'.pred')
            recalls=[(p[target==k]==k).mean() for k in np.unique(target)]
            row=dict(dataset=dataset,model=model,condition=name,correct=correct,total=len(p),
                     accuracy=round(100*correct/len(p),4),changed=int((p!=clean[:,j]).sum()),
                     balanced=round(100*np.mean(recalls),4))
            threes=p[target==3]
            row.update(threes=len(threes),correct_3=int((threes==3).sum()),
                       three_as_8=int((threes==8).sum()),three_as_5=int((threes==5).sum()),
                       false_3=int(((p==3)&(target!=3)).sum()))
            rows.append(row)
        print(dataset,name,[r['accuracy'] for r in rows[-len(models):]],flush=True)
    return rows

if __name__=='__main__':
    rows=[]
    for dataset,(x,target) in [('MNIST',(digits,y)),('USPS',usps),('UCI',uci)]:
        np.testing.assert_allclose(project(x[:40]),fmap(x[:40]),atol=1e-8)
        rows.extend(benchmark(dataset,x,target,digit_models,mnist))
    assert len(rows)==90 and sum(r['total'] for r in rows)==413820
    with open('results/stress.csv','w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
