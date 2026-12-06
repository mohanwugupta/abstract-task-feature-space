"""Observed-choice convex readout for offline audit refits and synthetic fixtures."""
from .core import *
from scipy.optimize import minimize
from scipy import sparse
from scipy.special import expit

def fit(x,a,b,q,k,n,penalty=.01):
    a,b,q,k,n=[np.asarray(v) for v in [a,b,q,k,n]]
    if not n.sum()>0 or np.any(k<0) or np.any(k>n):raise ValueError('Observed counts required')
    ids=sorted(set(a[n>0])|set(b[n>0]))
    if sparse.issparse(x):mean=None;scale=None;xx=x;D=sparse.hstack([xx[a]-xx[b],sparse.csr_matrix(q[:,None])],format='csr')
    else:
        mean=x[ids].mean(0);scale=x[ids].std(0);scale[scale<1e-8]=1;xx=(x-mean)/scale;D=np.column_stack([xx[a]-xx[b],q])
    weights=np.zeros(len(n))
    for edge in set(zip(a,b)):
        ii=np.flatnonzero((a==edge[0])&(b==edge[1]));den=n[ii].sum()
        if den:weights[ii]=n[ii]/den
    weights/=weights.sum();y=k/np.maximum(n,1);reg=np.r_[np.full(x.shape[1],penalty),.001]
    def objective(t):
        z=D@t;v=np.logaddexp(0,z)-y*z
        return weights@v+.5*np.dot(reg,t*t),np.asarray(D.T@(weights*(expit(z)-y))).ravel()+reg*t
    r=minimize(objective,np.zeros(D.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=1000,ftol=1e-12,gtol=1e-7,maxls=40));f,g=objective(r.x)
    return dict(theta=r.x,mean=mean,scale=scale,training_ids=ids,converged=bool(r.success),gradient=float(np.max(np.abs(g))),iterations=r.nit,objective=float(f),message=str(r.message),penalty=penalty)

def predict(m,x,a,b,q):
    a,b,q=map(np.asarray,[a,b,q]);xx=x if m['mean'] is None else (x-m['mean'])/m['scale'];u=np.asarray(xx@m['theta'][:-1]).ravel()
    return u[a]-u[b]+m['theta'][-1]*q

def arrays(edges,K=10,seed=0):
    a=[];b=[];q=[];k=[];n=[]
    for e in edges:
        for j,sign in enumerate([1,-1]):
            # Hash-addressed independent permutations: nested across all K and edge budgets.
            key=int(hashlib.sha256(f"slots:{seed}:{e['pair_id']}:{sign}".encode()).hexdigest()[:16],16)
            ix=np.random.default_rng(key).permutation(10)[:K];vv=[e['slots'][j][i] for i in ix];valid=[v for v in vv if v is not None]
            a.append(e['a']);b.append(e['b']);q.append(sign);k.append(sum(valid));n.append(len(valid))
    return [np.asarray(v) for v in [a,b,q,k,n]]
