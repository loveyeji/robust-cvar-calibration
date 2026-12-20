"""Run from repository root. All risk differences are basis points per period."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from cvar_calib import concentration_bound, max_transport_cost, certificate, population_cvar
from decision import ETAS, FEATURES, GROUPS, diagnostics, predict, ridge, select, solve

GRID = np.r_[0,ETAS]


def settings():
    # split, dimension, sample size, stress mass, loss, support generator
    for n in (250,500,1000):
        for prob in (.01,.05,.10):
            yield 'train',5,n,prob,.07,'normal'
    for n in (250,500):
        yield 'tune',5,n,.03,.09,'normal'
        yield 'interpolation',5,n,.07,.07,'normal'
        yield 'shift',5,n,.01,.12,'t4'
        yield 'shift',10,n,.05,.07,'normal'


def market(d,loss,family,multi=False):
    # Fixed atoms, NOT a continuous Gaussian or Student-t population.
    rng = np.random.default_rng(312+d)
    z = rng.normal(size=(12,d)) if family=='normal' else rng.standard_t(4,(12,d))/np.sqrt(2)
    base = .001 + .013*z + .006*rng.normal(size=(12,1))
    stress = np.linspace(.5,1.5,d)[None,:]
    if multi:
        if d<3:
            raise ValueError('Need at least three assets for five permutations')
        rows = []
        while len(rows)<5:
            atom = tuple(rng.permutation(stress[0]))
            if atom not in rows:
                rows.append(atom)
        stress = np.array(rows)
    return np.vstack([base,-loss*stress])


def masses(prob,k):
    return np.r_[np.full(12,(1-prob)/12),np.full(k-12,prob/(k-12))]


def trial(config,rep,args):
    split,d,n,prob,loss,family = config
    key = '_'.join(map(str,config))
    rng = np.random.default_rng([args.seed,rep,d,n,int(prob*1000),int(loss*1000),int(family=='t4')])
    X = market(d,loss,family,args.multi)
    P = masses(prob,len(X))
    ids = rng.choice(len(X),n,p=P)
    freq = lambda ix: np.bincount(ix,minlength=len(X))/len(ix)
    p = freq(ids)
    a = args.alpha
    t = perf_counter()
    w0,_ = solve(X,p,a)
    t1 = perf_counter()
    z = diagnostics(X,p,n,a,args.B,rng,w0)
    t2 = perf_counter()
    grid = [solve(X,p,a,e) for e in ETAS]
    t3 = perf_counter()
    W = np.array([w0]+[w for w,_ in grid])
    r = concentration_bound(n,len(X),max_transport_cost(X))
    cert = [certificate(v,e,r) for (_,v),e in zip(grid,ETAS)]
    joint,bound = solve(X,p,a,radius=r)
    train,val = np.split(ids,[int(.8*n)])
    candidates = [solve(X,freq(train),a,e)[0] for e in GRID]
    cv = np.argmin([population_cvar(w,X,freq(val),a) for w in candidates])
    # Population evaluation only after all observable choices are constructed.
    base = population_cvar(w0,X,P,a)
    benefit = lambda w: (base-population_cvar(w,X,P,a))*1e4
    y = np.array([benefit(w) for w in W])
    rec = dict(setting=key,split=split,rep=rep,stress_count=int((ids>=12).sum()),
               empirical_bp=base*1e4,oracle_bp=y.max(),oracle_j=y.argmax(),
               validation_j=cv,certificate_j=1+np.argmin(cert),joint_bound=bound,
               ordinary_s=t1-t,bootstrap_s=t2-t1,grid_s=t3-t2,**dict(zip(FEATURES,z)))
    for j in range(len(GRID)):
        rec[f'y{j}'] = y[j]
        rec[f'w{j}'] = json.dumps(W[j].tolist())
    for name,w in [('joint',joint),('equal',np.ones(d)/d)]:
        rec[name+'_bp'] = benefit(w)
        rec[name+'_w'] = json.dumps(w.tolist())
    return rec


def evaluate(df,args):
    Z = df[FEATURES].to_numpy()
    Y = df[[f'y{j}' for j in range(1,len(GRID))]].to_numpy()
    tr,va = [df.split.eq(s).values for s in ('train','tune')]
    fixed = int(Y[tr].mean(0).argmax())+1
    bundle = dict(alpha=args.alpha,bootstrap_count=args.B,delta=args.delta,grid=GRID.tolist(),fixed=fixed)
    for name,cols in GROUPS.items():
        fits = [ridge(Z[tr],Y[tr],cols,l) for l in (.1,1,10,100)]
        bundle[name] = min(fits,key=lambda m:np.mean((predict(m,Z[va])-Y[va])**2))
    out = []
    for i,row in df[~(tr|va)].iterrows():
        choices = dict(empirical=0,fixed=fixed,validation=row.validation_j,
                       certificate=row.certificate_j,oracle=row.oracle_j,joint=None,equal=None)
        preds = {}
        for name in GROUPS:
            preds[name] = predict(bundle[name],Z[i])
            choices[name] = select(preds[name],args.delta)
        _,d,_,prob,loss,family = row.setting.split('_')
        X = market(int(d),float(loss),family,args.multi)
        P = masses(float(prob),len(X))
        for method,j in choices.items():
            y = row[f'y{j}'] if j is not None else row[method+'_bp']
            w = np.array(json.loads(row[f'w{j}'] if j is not None else row[method+'_w']))
            pred = preds.get(method)
            out.append(dict(setting=row.setting,rep=row.rep,method=method,choice=j,
                split=row.split,gain_bp=y,harm=y < -0.01,material=y>args.delta,
                harm_bp=max(-y,0),regret_bp=row.oracle_bp-y,mean_bp=P@X@w*1e4,hhi=w@w,
                selected_bp=(pred[j-1] if j else 0) if pred is not None else None,
                mae_bp=np.abs(pred-Y[i]).mean() if pred is not None else None))
    return pd.DataFrame(out),bundle


def main():
    p = argparse.ArgumentParser()
    for key,v in dict(reps=30,B=50,seed=20261220,alpha=.95,delta=5.,out='run').items():
        p.add_argument('--'+key,type=type(v),default=v)
    p.add_argument("--multi",action="store_true")
    args = p.parse_args()
    path = Path(args.out)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError('Use a fresh --out directory')
    path.mkdir(exist_ok=True,parents=True)
    data = []
    for config in settings():
        print(config,flush=True)
        data.extend(trial(config,r,args) for r in range(args.reps))
    df = pd.DataFrame(data)
    out,model = evaluate(df,args)
    df.to_csv(path/'datasets.csv',index=False)
    out.to_csv(path/'decisions.csv',index=False)
    (path/'model.json').write_text(json.dumps(model,indent=2))
    (path/'config.json').write_text(json.dumps(vars(args),indent=2))
    for group in ['split','setting']:
        summary = out.groupby([group,'method']).agg(
            mean_bp=('gain_bp','mean'),median_bp=('gain_bp','median'),
            harm_rate=('harm','mean'),harm_bp=('harm_bp','mean'),material=('material','mean'),
            regret_bp=('regret_bp','mean'),return_bp=('mean_bp','mean'),hhi=('hhi','mean'),
            mae_bp=('mae_bp','mean'),forecast_bp=('selected_bp','mean'))
        summary.to_csv(path/(group+'.csv'))
    print(summary.head())


if __name__=='__main__':
    main()
