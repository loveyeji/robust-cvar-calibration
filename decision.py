"""Finite-support minimum-CVaR. No population probabilities enter this module."""
import clarabel
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from cvar_calib import population_cvar

ETAS = np.geomspace(1e-6, .01, 5)
GROUPS = dict(A=[0,1,2,3,4,5], B=[0,1,2,3,4,5,6],
              C=[0,1,2,3,4,5,7,8], D=list(range(9)))
FEATURES = 'n ratio scale M severity joint SR Sw SD'.split()


def solve(X, p, alpha, eta=0., radius=0.):
    """Exact hinge, no regularizer. X includes even zero-count scenarios.
    Variables w, tau, a, z. z_i >= 0 and z_i >= -w'y-tau-(1-alpha)*a*c_iy.
    eta=radius=0 uses only diagonal constraints, with a pinned to zero.
    """
    X, p = np.asarray(X), np.asarray(p)
    k, d = X.shape
    if (not 0 < alpha < 1 or min(eta,radius) < 0 or p.shape != (k,)
            or not np.isclose(p.sum(),1) or p.min()<0 or not np.isfinite(X).all()):
        raise ValueError("Invalid empirical distribution or parameters")
    q = 1-alpha
    robust = eta>0 or radius>0
    i,j = np.indices((k,k)).reshape(2,-1) if robust else (np.arange(k),)*2
    c = ((X[i]-X[j])**2).sum(1)
    m = d+2+k
    equality = np.zeros((1 if robust else 2,m))
    equality[0,:d] = 1
    if not robust:
        equality[1,d+1] = 1
    positive = -np.eye(m)[np.arange(m)!=d]
    constraints = np.column_stack([-X[j], -np.ones(len(i)), -q*c, -np.eye(k)[i]])
    A = sparse.csc_matrix(np.vstack([equality,positive,constraints]))
    b = np.zeros(A.shape[0])
    b[0] = 1
    costs = np.r_[np.zeros(d),1.,radius,p/q]
    h = np.zeros(m)
    h[d+1] = eta
    opts = clarabel.DefaultSettings()
    opts.verbose = False
    opts.tol_gap_abs = opts.tol_feas = 1e-9
    cones = [clarabel.ZeroConeT(len(equality)),
             clarabel.NonnegativeConeT(len(b)-len(equality))]
    sol = clarabel.DefaultSolver(sparse.diags(h,format='csc'), costs, A, b, cones, opts).solve()
    if str(sol.status) not in ('Solved','AlmostSolved') or sol.r_prim>1e-6 or sol.r_dual>1e-6:
        raise ArithmeticError(str(sol.status))
    w = np.maximum(sol.x[:d],0)
    w /= w.sum()
    t,a = sol.x[d],max(0.,sol.x[d+1])
    u = t + np.maximum(-X@w-t,0)/q
    g = p @ (u[None,:]-a*cdist(X,X,'sqeuclidean')).max(1) if robust else p@u
    value = g + eta*a*a/2 + radius*a
    if abs(value-sol.obj_val)>1e-6:
        raise ArithmeticError('dual re-evaluation failed')
    return w,value


def diagnostics(X,p,n,alpha,B,rng,w):
    """Multinomial counts are joint row resampling for a finite domain."""
    if B<2:
        raise ValueError('B must exceed one')
    risk = lambda v,r: population_cvar(v,X,r,alpha)
    M = risk(w,p)
    fixed,dist,loss = [],[],[]
    for pb in rng.multinomial(n,p,B)/n:
        wb,_ = solve(X,pb,alpha)
        fixed.append(risk(w,pb))
        dist.append(np.sum((wb-w)**2))
        loss.append(max(0,risk(wb,p)-M))
    eq = np.ones(X.shape[1])/X.shape[1]
    r = X@eq
    scale = max(1e-6,np.sqrt(p@((r-p@r)**2)))
    return np.array([n,len(w)/n,scale,M/scale,risk(eq,p)/scale,
                     p@(X<-.02).all(1),np.std(fixed,ddof=1)/scale,
                     np.sqrt(np.mean(dist)),np.mean(loss)/scale])


def ridge(Z,Y,cols,lam):
    x = Z[:,cols]
    mu,sd = x.mean(0),x.std(0)
    sd[sd<1e-10] = 1
    x = (x-mu)/sd
    coef = np.linalg.solve(x.T@x+lam*np.eye(len(cols)),x.T@(Y-Y.mean(0)))
    return dict(cols=cols,mu=mu.tolist(),sd=sd.tolist(),
                coef=coef.tolist(),offset=Y.mean(0).tolist())


def predict(model,z):
    x = (np.asarray(z)[...,model['cols']]-model['mu'])/model['sd']
    return x@model['coef']+model['offset']


def select(pred,delta=5.):
    return 0 if max(pred)<=delta else int(np.argmax(pred))+1


def recommend(returns,support,bundle,group='D',seed=42):
    """Known domain only. Return empirical when predicted benefit <= threshold (bp)."""
    X = np.asarray(support,float)
    rows = {tuple(row):i for i,row in enumerate(X)}
    if len(rows)!=len(X) or not len(returns):
        raise ValueError('Need unique support and nonempty data')
    try:
        ids = [rows[tuple(r)] for r in returns]
    except KeyError as e:
        raise ValueError('Outside known finite support') from e
    p = np.bincount(ids,minlength=len(X))/len(ids)
    alpha = bundle['alpha']
    w,_ = solve(X,p,alpha)
    z = diagnostics(X,p,len(ids),alpha,bundle['bootstrap_count'],np.random.default_rng(seed),w)
    pred = predict(bundle[group],z)
    j = select(pred,bundle['delta'])
    eta = bundle['grid'][j]
    if j:
        w,_ = solve(X,p,alpha,eta)
    return dict(weights=w,eta=eta,predicted_bp=pred,features=dict(zip(FEATURES,z)))
