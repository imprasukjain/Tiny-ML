from data import root
import hashlib,urllib.request
files={'optdigits.zip': ('https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip',
                   '0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0'),
 't10k-images-idx3-ubyte.gz': ('https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz',
                               '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'),
 't10k-labels-idx1-ubyte.gz': ('https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz',
                               'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'),
 'train-images-idx3-ubyte.gz': ('https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz',
                                '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609'),
 'train-labels-idx1-ubyte.gz': ('https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz',
                                '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'),
 'pendigits-orig.tra.Z': ('https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits-orig.tra.Z',
                          'ceae25d05f1ccfed4d27ca2e5766370fb32ddd685a647567e84cf7685aa7ac8b'),
 'pendigits-orig.tes.Z': ('https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits-orig.tes.Z',
                          '55ff1032e789eae273d0a4a1831dd61a2418f36ec5c0647457aa767b36d65960'),
 'usps.bz2': ('https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2',
              '3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f'),
 'usps.t.bz2': ('https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2',
                'a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e')}
root.mkdir(exist_ok=True,parents=True)
for name,(url,expected) in files.items():
    path=root/name
    if not path.exists():
        print('Downloading',name)
        with urllib.request.urlopen(url,timeout=180) as r:
            data=r.read()
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError(name)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(name)
