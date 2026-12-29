import ctypes as c, json, os, sys
from data import *
def groups(key):
    a=np.load(root/(key+'.npz'))
    out=[]
    for j in range(3):
        x=a[f'f{j}']
        out.append((x/np.linalg.norm(x,axis=1,keepdims=True),a[f'y{j}']))
    return out
valid=groups('valid')
train=groups('train')
lib=c.CDLL('./sweep.so')
lib.sweep.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_uint,c.c_float,c.c_float]
lib.sweep.restype=None
alphabet=bytes(i for i in range(32,127) if i not in [34,92])
M=np.ascontiguousarray(weights(alphabet+b'   ').T,dtype='f')
def assess(s):
    mat=weights(s)
    return np.array([((x@mat).argmin(1)==y).mean() for x,y in valid])
def score(a):
    return a.mean()-max(0,0.933-a[0])*.75
def run(seed,rounds):
    rng=np.random.default_rng(seed)
    winners={orig:assess(orig)}
    if seed!=42:
        for line in open(root/'candidates42.jsonl'):
            s,a,_=json.loads(line)
            winners[s.encode()]=np.array(a)
    outfile=open(root/f'candidates{seed}.jsonl','w')
    for t in range(rounds):
        rank=sorted(winners,key=lambda s:score(winners[s]),reverse=True)
        start=rank[0] if t==0 or rng.random()<.25 else rank[rng.integers(min(10,len(rank)))]
        curr=np.array([alphabet.index(b) for b in start],dtype='i')
        if t>0:
            j=rng.choice(57,size=rng.integers(2,11),replace=False)
            if rng.random()<.4:curr[j]=[alphabet.index(orig[l]) for l in j]
            else:curr[j]=rng.integers(93,size=len(j))
        m=rng.choice([.055,.08,.105,.13])
        ratio=int(rng.choice([2,3,4,5])) if seed!=42 else 1
        if seed!=42:m=rng.choice([.025,.035,.045,.055,.075])
        for epoch,n in enumerate([380,680,1200,1900,2700,2700]):
            sample=[rng.choice(len(x),size=n*(ratio if i==0 else 1),replace=False) for i,(x,y) in enumerate(train)]
            x=np.ascontiguousarray(np.vstack([g[0][idx] for g,idx in zip(train,sample)]),dtype='f')
            y=np.ascontiguousarray(np.hstack([g[1][idx] for g,idx in zip(train,sample)]),dtype='i')
            lib.sweep(x.ctypes.data,y.ctypes.data,len(y),M.ctypes.data,curr.ctypes.data,int(rng.integers(2**31)),m if epoch<5 else .035,(.38 if seed==42 else .18) if epoch<4 else .16)
            s=bytes(alphabet[j] for j in curr)
            if s not in winners:
                a=assess(s)
                winners[s]=a
                print(json.dumps([s.decode(),a.tolist(),score(a)]),file=outfile,flush=True)
        if t%10==0:
            best=max(winners,key=lambda s:score(winners[s]))
            print(seed,t,best,winners[best],score(winners[best]),flush=True)
    outfile.close()
if __name__=='__main__':run(*map(int,sys.argv[1:]))
