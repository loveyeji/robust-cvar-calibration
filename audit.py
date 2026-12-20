"""Conditional paired inference and a small solver sensitivity study."""
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from cvar_calib import robust_score_and_grad, softmax, population_cvar
from decision import diagnostics, recommend, solve
from study import market, masses


def paired(path):
    data = pd.read_csv(path/'datasets.csv')
    out = pd.read_csv(path/'decisions.csv')
    assert np.isfinite(data.select_dtypes('number')).all().all()
    assert not data.duplicated(['setting','rep']).any()
    assert set(out.setting) == set(data.loc[data.split.isin(['interpolation','shift']),'setting'])
    assert (out.loc[~out.method.isin(['joint','equal']),'regret_bp']>=-1e-7).all()
    rng = np.random.default_rng(671)
    rows = []
    for key,g in out.groupby('setting'):
        table = g.pivot(index='rep',columns='method',values='gain_bp')
        assert not table.isna().any().any()
        idx = rng.integers(len(table),size=(5000,len(table)))
        for lhs,rhs in ([(m,'empirical') for m in table]+[('D',m) for m in ['A','B','C','fixed','validation']]):
            v = (table[lhs]-table[rhs]).to_numpy()
            lo,hi = np.quantile(v[idx].mean(1),[.025,.975])
            rows.append([key,lhs,rhs,len(v),v.mean(),lo,hi])
    pd.DataFrame(rows,columns='setting method against n mean_bp low high'.split()).to_csv(
        path/'paired.csv',index=False)
    table = data.groupby('setting')
    summary = table[['oracle_bp','ordinary_s','bootstrap_s','grid_s']].mean()
    summary['missed_stress'] = table.stress_count.apply(lambda x:(x==0).mean())
    summary['potential_above_delta'] = table.oracle_bp.apply(lambda x:(x>json.loads((path/"config.json").read_text())["delta"]).mean())
    summary.to_csv(path/'design.csv')
    print(path, data[['ordinary_s','bootstrap_s','grid_s']].mean().to_dict())


def sensitivity():
    # Separate matched smooth SGLD diagnostic. No tuning on these observations.
    rows = []
    for prob in [.01,.05]:
        X = market(5,.07,'normal',True)
        P = masses(prob,len(X))
        ids = np.random.default_rng(773).choice(len(X),250,p=P)
        sample = X[ids]
        p = np.bincount(ids,minlength=len(X))/250
        base = solve(X,p,.95)[0]
        for eta in [.0001,.01]:
            args = (X,eta,.01,.95,.01,2)
            exact = solve(X,p,.95,eta)[0]
            start = np.r_[np.zeros(5),.04,1.]
            best = min((minimize(robust_score_and_grad,start*np.r_[np.ones(6),scale],
                                 args=(sample,*args),jac=True,method='L-BFGS-B')
                        for scale in [1.,10.]),key=lambda r:r.fun)
            for seed in range(3):
                rng = np.random.default_rng(seed)
                x = best.x.copy()
                # Local stability test initialized at deterministic reference.
                step,beta = .0002,1000
                for _ in range(1000):
                    minibatch = sample[rng.integers(len(sample),size=32)]
                    grad = robust_score_and_grad(x,minibatch,*args)[1]
                    x += -step*grad + np.sqrt(2*step/beta)*rng.normal(size=len(x))
                value = robust_score_and_grad(x,sample,*args)[0]
                w = softmax(x[:-2])
                risk = lambda v: population_cvar(v,X,P,.95)*1e4
                rows.append([prob,eta,seed,best.success,best.fun,value,value-best.fun,
                             risk(base),risk(exact),risk(softmax(best.x[:-2])),risk(w)])
    pd.DataFrame(rows,columns=('stress eta seed ref_ok ref_J sgld_J gap '
                 'lp_bp qp_bp softmax_bp sgld_bp').split()).to_csv('sensitivity.csv',index=False)


def stability(path):
    bundle = json.loads((path/'model.json').read_text())
    records = []
    for prob in [.01,.05,.10]:
        X = market(5,.07,'normal',True)
        P = masses(prob,len(X))
        for seed in range(5):
            sample = X[np.random.default_rng(seed).choice(len(X),250,p=P)]
            for B in [50,100,200]:
                start = perf_counter()
                obs = recommend(sample,X,dict(bundle,bootstrap_count=B),seed=1001+seed)
                records.append(dict(prob=prob,rep=seed,B=B,eta=obs['eta'],
                                    seconds=perf_counter()-start,**obs['features']))
    pd.DataFrame(records).to_csv(path/'stability.csv',index=False)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='smooth':
            sensitivity()
        else:
            paired(Path(arg))
            if json.loads((Path(arg)/'config.json').read_text()).get('multi'):
                stability(Path(arg))
