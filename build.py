from pathlib import Path
import csv,base64,gzip,json
def b64(x):return base64.b64encode(x).decode()
def src(name):return Path('src',name).read_text()
with open('results/stress.csv') as f:rows=list(csv.DictReader(f))
data=Path('data')
raw=gzip.open(data/'t10k-images-idx3-ubyte.gz').read()[16:]
labels=gzip.open(data/'t10k-labels-idx1-ubyte.gz').read()[8:]
examples=[b64(raw[i*784:(i+1)*784]) for i in map(labels.index,range(10))]
conditions=list(dict.fromkeys(row['condition'] for row in rows))
assert len(conditions)==15 and len(rows)==90
models=['Model Alpha','Model Beta']
def seed(path):
    code=Path(path).read_bytes()
    key=code.split(b'"')[1]
    assert len(code)==154 and len(key)==57
    return json.dumps(key.decode('ascii'))
sources=['MNIST','USPS','UCI']
for dataset in sources:
    for model in models:
        assert [r['condition'] for r in rows if r['model']==model and r['dataset']==dataset]==conditions
def averages(model,clean):
    means=[]
    for source in sources:
        values=[int(r['correct'])/int(r['total']) for r in rows if r['model']==model and r['dataset']==source and (r['condition']=='Original')==clean]
        means.append(sum(values)/len(values))
    return means+[sum(means)/len(means)]
def score_row(label,values):
    cells=''.join(f'<td>{v:.2%}</td>' for v in values)
    return f'<tr><td>{label}</td>{cells}</tr>'
def table(clean):
    scores=[averages(model,clean) for model in models]
    lines=[score_row(key,values) for key,values in zip(sources+['Mean'],zip(*scores))]
    return '<table class="compare"><thead><tr><th>Source</th>'+''.join('<th>'+m+'</th>' for m in models)+'</tr></thead><tbody>'+''.join(lines)+'</tbody></table>'
summary=''.join(score_row(label,[averages(model,clean)[-1] for model in models])
                for label,clean in [('Clean',True),('Stress mean',False)])
options=''.join(f'<option value="{i}">{name}</option>' for i,name in enumerate(conditions))
parts=dict(DIGITS=src('digits.html'),RESULTS=src('results.html'),CSS=src('styles.css'),JS=src('digit.js')+src('ui.js'),
    CLEAN=table(True),DISTORTED=table(False),SUMMARY=summary,
    ALPHA=seed('models/alpha.py'),BETA=seed('models/beta.py'),
    OPTIONS=options,REPORT=json.dumps(rows),EXAMPLES=json.dumps(examples))
html=src('template.html')
for k,v in parts.items():html=html.replace('@'+k+'@',v)
Path('index.html').write_text(html)
