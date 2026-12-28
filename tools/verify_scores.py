import csv,json,hashlib,statistics
from pathlib import Path
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
p=Path('results/final')
def read(f):return list(csv.DictReader(open(f)))
def save(f,rows):
 with open(f,'w') as o:
  w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
assert hashlib.sha256(Path('data/test.csv').read_bytes()).hexdigest()=='88285c2331eeddb11af062557b4efbb891f138b76cd33158887129bb708f0bc9'
truth=read('data/test.csv');scores=json.load(open(p/'scores.json'))
classes=['wrong_item','quality_issue','delivery_service','product_feedback']
assert len(scores)==7
allruns=[];preds={}
for name,metrics in scores.items():
 rows=read(p/(name+'.csv'));preds[name]={r['id']:r for r in rows}
 assert len(rows)==len(preds[name])==100
 for r in truth:
  assert all(r[k]==preds[name][r['id']][k] for k in ['language','label'])
 for lang in ['all','kk','ru']:
  sel=[r for r in truth if lang=='all' or r['language']==lang]
  a=[r['label'] for r in sel];b=[preds[name][r['id']]['prediction'] for r in sel]
  assert abs(f1_score(a,b,labels=classes,average='macro',zero_division=0)-metrics[lang]['macro_f1'])<1e-10
  assert accuracy_score(a,b)==metrics[lang]['accuracy']
  assert confusion_matrix(a,b,labels=classes).tolist()==metrics[lang]['matrix']
 allruns.append(dict(run=name,n=100,correct=round(metrics['all']['accuracy']*100),accuracy=metrics['all']['accuracy'],macro_f1=metrics['all']['macro_f1']))
save(p/'all_runs.csv',allruns)
for row in read(p/'summary.csv'):
 if row['language']=='mixed':continue
 for m in ['macro_f1','accuracy']:
  vals=[scores[row['model']+'_'+str(i)][row['language']][m] for i in [42,43,44]]
  for suffix,fn in [('mean',statistics.mean),('sd',statistics.stdev)]:assert abs(float(row[m+'_'+suffix])-fn(vals))<1e-10
print('700 predictions, all scored groups, matrices, means and sample SD verified')
