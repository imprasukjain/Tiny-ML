from search import *
def refine():
    rng=np.random.default_rng(99)
    winners={orig:assess(orig)}
    for key,limit in [(42,836),(77,650)]:
        for line in (root/f'candidates{key}.jsonl').read_text().splitlines()[:limit]:
            s,a,_=json.loads(line)
            winners[s.encode()]=np.array(a)
    outfile=open(root/'candidates99.jsonl','w')
    for t in range(280):
        penalty=rng.choice([.3,.6,.9,1.5])
        keys=list(winners)
        values=np.array(list(winners.values()))
        ranks=np.argsort(-(values.mean(1)-np.maximum(0,.935-values[:,0])*penalty))
        start=keys[ranks[rng.integers(10)]]
        curr=np.array([alphabet.index(b) for b in start],dtype='i')
        j=rng.choice(57,size=rng.integers(1,6),replace=False)
        curr[j]=rng.integers(93,size=len(j))
        ratio=rng.choice([3,4,5,7,9])
        for epoch,n in enumerate([900,1700,2600]):
            sample=[rng.choice(len(x),size=n*(ratio if i==0 else 1),replace=False) for i,(x,y) in enumerate(train)]
            x=np.ascontiguousarray(np.vstack([g[0][idx] for g,idx in zip(train,sample)]),dtype='f')
            y=np.ascontiguousarray(np.hstack([g[1][idx] for g,idx in zip(train,sample)]),dtype='i')
            lib.sweep(x.ctypes.data,y.ctypes.data,len(y),M.ctypes.data,curr.ctypes.data,int(rng.integers(2**31)),[.065,.04,.025][epoch],[.23,.14,.09][epoch])
            s=bytes(alphabet[j] for j in curr)
            if s not in winners:
                a=assess(s)
                winners[s]=a
                print(json.dumps([s.decode(),a.tolist(),score(a)]),file=outfile,flush=True)
        if t%50==0:print(t,start,winners[start],flush=True)
    outfile.close()
refine()
