from rank import *
import csv
candidates=items()
if candidates:
    with open('candidates.csv','w') as fp:
        out=csv.writer(fp)
        out.writerow(['string_hex','mnist','usps','uci'])
        for s,v in candidates.items(): out.writerow([s.encode().hex(),*v])
else:
    with open('candidates.csv') as fp:
        rows=csv.reader(fp)
        next(rows)
        candidates={bytes.fromhex(r[0]).decode():np.array(r[1:],float) for r in rows}
s=max((s for s,v in candidates.items() if v[0]>=.92),key=lambda s:candidates[s].mean())
print('candidates',len(candidates),'selection',s,candidates[s],candidates[s].mean())
new=Path('original.py').read_bytes().replace(orig,s.encode('ascii'))
assert len(new)==154 and len(s)==57
compile(new,'../models/beta.py','exec')
Path('../models/beta.py').write_bytes(new)
