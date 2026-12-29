from pathlib import Path
import numpy as np, subprocess, tempfile
with tempfile.TemporaryDirectory() as folder:
    exe=Path(folder)/'check'
    subprocess.run(['g++','-O3','-ffp-contract=off','check.cpp','-o',exe],check=True)
    for key in ['MNIST','USPS','UCI']:
        path=Path('../.cache/stress-'+key+'.raw')
        result=np.frombuffer(subprocess.check_output([exe],stdin=path.open('rb')),np.uint8).reshape(-1,2)
        for j,model in enumerate(['Alpha','Beta']):
            reference=np.fromfile('../.cache/stress-'+key+'-Model '+model+'.pred',np.uint8)
            assert len(result)==len(reference)>0
            np.testing.assert_array_equal(reference, result[:,j])
            print(key, model, len(reference), 'matched')
