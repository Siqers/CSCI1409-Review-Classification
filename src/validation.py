"""Recompute validation predictions using each checkpoint. Never read test data."""
import json,statistics,gc
from .data import splits,DATA,digest
from .schema import write_csv
from .models import build,predict
from .metrics import RUNS,scores
from .train import WEIGHTS,RESULTS

_,val=splits()
report=[]
for kind,seed in RUNS:
    name=f"{kind}_{seed}"
    path=WEIGHTS/name
    meta=json.loads((path/'run.json').read_text())
    assert all(digest(DATA/f'{k}.csv')==v for k,v in meta['data'].items())
    model,enc=build(kind,directory=path)
    preds=[]
    for i in range(0,len(val),16):
        preds.extend(predict(model,enc,[r['text'] for r in val[i:i+16]],'cpu',meta['max_len']))
    result=scores([r['label'] for r in val],[p[0] for p in preds])
    assert abs(meta['val_macro_f1']-result['macro_f1'])<1e-8
    write_csv(RESULTS/'validation'/f'{name}.csv',[dict(id=r['id'],truth=r['label'],pred=p[0],confidence=p[1]) for r,p in zip(val,preds)])
    report.append(dict(model=kind,seed=seed,epoch=meta['best_epoch'],accuracy=result['accuracy'],macro_f1=result['macro_f1']))
    if kind=='distilbert' and seed==42:
        print('Maximum training / validation token counts',*[max(len(enc(r['text'])['input_ids']) for r in split) for split in splits()])
    del model,enc
    gc.collect()
write_csv(RESULTS/'validation'/'summary.csv',report)
for model in ('lstm','distilbert'):
    f=[r['macro_f1'] for r in report if r['model']==model]
    print(model,statistics.mean(f),statistics.stdev(f))
