"""Out-of-sample forecast errors, scenario maps and model diagnostics."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from decision import GROUPS,FEATURES,predict

path = Path(sys.argv[1] if len(sys.argv)>1 else 'results')
df = pd.read_csv(path/'datasets.csv')
model = json.loads((path/'model.json').read_text())
test = df[df.split.isin(['interpolation','shift'])].copy()
Z = test[FEATURES].to_numpy()
assert len(test)==6*json.loads((path/"config.json").read_text())["reps"]
rows = []
for name in GROUPS:
    pred = predict(model[name],Z)
    for j in range(1,len(model['grid'])):
        rows.append(pd.DataFrame(dict(setting=test.setting,rep=test.rep,method=name,
                                     eta=model['grid'][j],pred=pred[:,j-1],gain=test[f'y{j}'])))
f = pd.concat(rows)
f['band'] = pd.cut(f.pred,[-np.inf,-5,0,5,10,np.inf])
f.groupby(['method','band'],observed=True).agg(n=('gain','size'),pred_bp=('pred','mean'),
    realized_bp=('gain','mean')).to_csv(path/'calibration.csv')
out = pd.read_csv(path/'decisions.csv')
out['active'] = out.choice>0
out = out.merge(test[['setting','rep','stress_count']],on=['setting','rep'],validate='many_to_one')
out['missed'] = out.stress_count==0
out[out.method.isin(GROUPS)].groupby(['setting','method','missed']).agg(
    n=('gain_bp','size'),activation=('active','mean'),gain_bp=('gain_bp','mean'),
    harm_rate=('harm','mean')).to_csv(path/'missed.csv')
for key,g in out.groupby('split'):
    print(key,g[g.method.isin(GROUPS)].groupby('method').active.sum())
t = df.melt(id_vars=['setting','rep'],value_vars=[f'y{i}' for i in range(1,6)])
t['eta'] = t.variable.str[1:].astype(int).map(dict(enumerate(model['grid'])))
t['harm'] = t.value<-.01
t.groupby(['setting','eta']).agg(mean_bp=('value','mean'),sd_bp=('value','std'),
                                harm=('harm','mean')).to_csv(path/'map.csv')
