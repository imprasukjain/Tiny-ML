from pathlib import Path
import csv,base64,gzip,json
def b64(x):return base64.b64encode(x).decode()
def src(name):return Path('src',name).read_text()
with open('results/stress.csv') as f:rows=list(csv.DictReader(f))
data=Path('data')
raw=gzip.open(data/'t10k-images-idx3-ubyte.gz').read()[16:]
labels=gzip.open(data/'t10k-labels-idx1-ubyte.gz').read()[8:]
pen=Path('src/pen_samples.raw').read_bytes()
assert len(pen)==7840
examples={'Pen on paper':[b64(pen[i*784:(i+1)*784]) for i in range(10)],
          'MNIST':[b64(raw[i*784:(i+1)*784]) for i in map(labels.index,range(10))]}
conditions=list(dict.fromkeys(row['condition'] for row in rows))
assert len(conditions)==15 and len(rows)%15==0
models=['Original','Model Beta','Model Alpha','Model Gamma','Model Delta']
def seed(path,size=57):
    code=Path(path).read_bytes()
    key=code.split(b'"')[1]
    assert len(key)==size and b'</' not in key
    return json.dumps(key.decode('ascii'))
sources=['Pen on paper','MNIST','UCI','USPS']
for dataset in sources:
    for model in models:
        found=[r['condition'] for r in rows if r['model']==model and r['dataset']==dataset]
        assert found==conditions or (not found and dataset=='USPS'),(model,dataset)
def average(model,source,clean):
    values=[int(r['correct'])/int(r['total']) for r in rows if r['model']==model and r['dataset']==source and (r['condition']=='Original')==clean]
    return sum(values)/len(values) if values else None
def score_row(label,source,clean):
    values=[average(model,source,clean) for model in models]
    best=max(v for v in values if v is not None)
    cells=''.join('<td>–</td>' if v is None else f'<td class="best">{v:.2%}</td>' if v==best else f'<td>{v:.2%}</td>' for v in values)
    return f'<tr><td>{label}</td>{cells}</tr>'
heads=''.join('<th>'+m.replace('Model ','')+'</th>' for m in models)
def table(clean):
    lines=[score_row(source,source,clean) for source in sources]
    return '<table class="compare"><thead><tr><th>Source</th>'+heads+'</tr></thead><tbody>'+''.join(lines)+'</tbody></table>'
summary=score_row('Pen on paper','Pen on paper',True)+score_row('Pen, 14 changes','Pen on paper',False)+score_row('MNIST','MNIST',True)
options=''.join(f'<option value="{i}">{name if i else "No change"}</option>' for i,name in enumerate(conditions))
parts=dict(DIGITS=src('digits.html'),RESULTS=src('results.html'),CSS=src('styles.css'),JS=src('digit.js')+src('ui.js'),
    CLEAN=table(True),DISTORTED=table(False),SUMMARY=summary,HEADS=heads,
    ORIGINAL=seed('search/original.py'),ALPHA=seed('models/alpha.py'),BETA=seed('models/beta.py'),GAMMA=seed('models/gamma.py'),
    DELTA=seed('models/delta.py',96),
    OPTIONS=options,REPORT=json.dumps(rows),EXAMPLES=json.dumps(examples))
html=src('template.html')
for k,v in parts.items():html=html.replace('@'+k+'@',v)
Path('index.html').write_text(html)
