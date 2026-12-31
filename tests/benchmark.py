"""Rebuild the digit benchmark from the repository root.

Needs photo/requirements.txt. If the USPS files are missing, their saved rows are kept as they are.
"""
import sys, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
from project import project
sys.path[:0]=['search','search/alpha','photo']
from data import fmap, mnist, root, uci, usps
from handwriting import prepare
from normalize import normalize
from pen import scans
from straighten import straighten
from tablet import pictures

cache=Path('.cache')
cache.mkdir(exist_ok=True)
digits,y=mnist('t10k')
keep=np.ones(len(y),dtype=bool)
keep[[np.flatnonzero(y==i)[0] for i in range(10)]]=False
digits,y=digits[keep],y[keep]
assert len(y)==9990 and (y==3).sum()==1009
digit_models={'Original':'search/original.py','Model Beta':'models/beta.py',
              'Model Alpha':'models/alpha.py','Model Gamma':'models/gamma.py','Model Delta':'models/delta.py',
              'Model Epsilon':'models/epsilon.py'}
def matrix(path):
    src=Path(path).read_bytes()
    seed=src.split(b'"')[1]
    assert (len(src),len(seed)) in [(154,57),(189,96),(213,120)]
    return np.array(list(seed),dtype=np.int64)**np.c_[11:21]
weights=[matrix(p) for p in digit_models.values()]
def predict(x):
    """Every model on the same pictures. Models Gamma and Delta straighten each one first, and Epsilon normalizes it."""
    upright=np.stack([straighten(a) for a in x])
    plain=project(x)
    inputs={'Model Gamma':project(upright),'Model Delta':project(upright,96),'Model Epsilon':project(normalize(x),120)}
    return np.column_stack([(inputs.get(name,plain)@W.T).argmin(1) for name,W in zip(digit_models,weights)])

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
    run=lambda batch:np.concatenate([fn(batch[i:i+256]) for i in range(0,len(batch),256)])
    whole=np.rint(x).astype(np.uint8)
    for name,batch in changes(whole):
        # Cleaned-up pen digits have fractional pixels. The changes, and the other ports, work on whole ones.
        pred=run(x if name=='Original' else batch)
        if name=='Original':
            clean=pred
            if '--verify' in sys.argv:
                batch.tofile('.cache/stress-'+dataset+'.raw')
                saved=pred if x.dtype==np.uint8 else run(batch)
        for j,model in enumerate(models):
            p=pred[:,j]
            correct=int((p==target).sum())
            if name=='Original':
                if '--verify' in sys.argv:
                    saved[:,j].astype(np.uint8).tofile('.cache/stress-'+dataset+'-'+model+'.pred')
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
    with open('results/stress.csv') as file:
        kept=[r for r in csv.DictReader(file) if r['dataset']=='USPS']
    rows=[]
    paths,target,_=zip(*scans(fitting=False))
    with Pool() as pool:
        pen=np.stack([clean for _,clean in pool.map(prepare,paths,64)])
    for dataset,source in [('MNIST',lambda:(digits,y)),('USPS',lambda:usps(True)),('UCI',lambda:uci('windep')),
                           ('Pen on paper',lambda:(pen,np.array(target))),('Tablet',lambda:pictures('tes')[:2])]:
        if dataset=='USPS' and not (root/'usps.t.bz2').exists():
            print('USPS files are missing. Keeping',len(kept),'saved rows.')
            rows.extend(kept)
            continue
        x,labels=source()
        np.testing.assert_allclose(project(x[:40]),fmap(x[:40]),atol=1e-8)
        rows.extend(benchmark(dataset,x,labels,digit_models,predict))
    with open('results/stress.csv','w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
