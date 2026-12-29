import sys,json,numpy as np
from data import *
def items():
    candidates={}
    for seed in [42,77,99]:
        p=root/f'candidates{seed}.jsonl'
        if p.exists():
            for line in open(p):
                s,a,k=json.loads(line)
                candidates[s]=np.array(a)
    return candidates
if __name__=='__main__':
    a=items()
    print('distinct',len(a))
    for low in [0,.917,.925,.93,.933,.935,.94,.943]:
        best=max(((s,v) for s,v in a.items() if v[0]>=low),key=lambda z:z[1].mean(),default=None)
        if best:print(low,best[0],best[1].round(4),best[1].mean().round(4))
