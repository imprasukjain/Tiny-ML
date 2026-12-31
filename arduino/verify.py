"""Compare the sketch's C++ code with the Python predictions saved by tests/benchmark.py --verify."""
from pathlib import Path
import numpy as np, subprocess, tempfile
with tempfile.TemporaryDirectory() as folder:
    exe=Path(folder)/'check'
    subprocess.run(['g++','-O3','-ffp-contract=off','check.cpp','-o',exe],check=True)
    for key in ['MNIST','USPS','UCI','Pen on paper','Tablet']:
        path=Path('../.cache/stress-'+key+'.raw')
        if not path.exists():
            print(key,'skipped, no saved input')
            continue
        result=np.frombuffer(subprocess.check_output([exe],stdin=path.open('rb')),np.uint8).reshape(-1,5)
        for j,model in enumerate(['Alpha','Beta','Gamma','Delta','Epsilon']):
            reference=np.fromfile('../.cache/stress-'+key+'-Model '+model+'.pred',np.uint8)
            assert len(result)==len(reference)>0
            differ=int((reference!=result[:,j]).sum())
            # The sketch straightens into whole bytes, and evens out Epsilon's, so a few of their closest calls can go the other way.
            assert differ<=(len(reference)//1000 if model in ('Gamma','Delta','Epsilon') else 0),(key,model,differ)
            print(key,model,len(reference)-differ,'of',len(reference),'matched')
