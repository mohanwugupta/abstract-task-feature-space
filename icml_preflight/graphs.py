"""Label-blind neutral graph plus explicitly synthetic adaptive sensitivity."""
from .core import *
from scipy.optimize import minimize
from scipy.special import expit
import networkx as nx

def pair(a,b):return tuple(sorted((int(a),int(b))))
def balanced(n,m,forbidden,seed):
    rng=np.random.default_rng(seed);order=rng.permutation(n);edges=set();d=2*m//n
    for offset in range(1,d//2+1):
        for i in range(n):edges.add(pair(order[i],order[(i+offset)%n]))
    if d%2:
        for i in range(n//2):edges.add(pair(order[i],order[i+n//2]))
    # Remaining edges are a matching, so degrees differ by at most one.
    need=m-len(edges);unused=set(range(n))
    while need:
        choices=[pair(a,b) for a in sorted(unused) for b in sorted(unused) if a<b and pair(a,b) not in edges]
        e=choices[int(rng.integers(len(choices)))];edges.add(e);unused-=set(e);need-=1
    # Remove excluded reserved edges using degree-preserving double-edge swaps.
    for bad in sorted(edges&forbidden):
        if bad not in edges:continue
        for _ in range(100000):
            c,d=sorted(edges)[int(rng.integers(len(edges)))];a,b=bad
            if len({a,b,c,d})<4:continue
            p,q=pair(a,c),pair(b,d)
            if p in edges or q in edges or p in forbidden or q in forbidden:continue
            edges.remove(bad);edges.remove((c,d));edges|={p,q};break
        else:raise ValueError('Cannot remove reserved collision')
    assert len(edges)==m and not edges&forbidden
    return sorted(edges)

def bt(edges,k,n,size=510):
    a=np.array([e[0] for e in edges]);b=np.array([e[1] for e in edges]);k=np.asarray(k);n=np.asarray(n)
    def obj(u):
        z=u[a]-u[b];res=(n*expit(z)-k)/n.sum();return float((n*np.logaddexp(0,z)-k*z).sum()/n.sum()+.0001*np.dot(u,u)/2),np.bincount(a,weights=res,minlength=size)-np.bincount(b,weights=res,minlength=size)+.0001*u
    r=minimize(obj,np.zeros(size),jac=True,method='L-BFGS-B',options={'maxiter':500,'gtol':1e-7});return r.x,r.success

def run(out,data,plan):
    n=510;A=sorted(pair(e['a'],e['b']) for e in data['train']);reserved={pair(e['a'],e['b']) for e in data['reserved']};B=balanced(n,len(A),reserved,plan['graph_seed']);allpairs=[(a,b) for a in range(n) for b in range(a+1,n) if (a,b) not in reserved];cats=[r['category'] for r in data['outcomes'][:n]]
    graphrows=[]
    for label,ee in [('A_historical_Luna',A),('B_neutral_balanced',B)]:
        G=nx.Graph();G.add_nodes_from(range(n));G.add_edges_from(ee);degrees=np.array([G.degree(i) for i in range(n)]);cells={tuple(sorted((cats[a],cats[b]))) for a,b in ee}
        graphrows.append(dict(graph=label,edges=len(ee),connected=nx.is_connected(G),outcomes_covered=int((degrees>0).sum()),min_degree=int(degrees.min()),max_degree=int(degrees.max()),category_pair_cells=len(cells),possible_category_pair_cells=465,observed_Luna_intersection=len(set(ee)&set(A)),reserved_overlap=len(set(ee)&reserved)))
    table(out/'GRAPH_COVERAGE.csv',graphrows);table(out/'model_agnostic_dataset/proposed_graph_B.csv',[dict(a=a,b=b,pair_id=f'{a}_{b}') for a,b in B])
    # Fixed semantic latent directions from existing R0; synthetic truth is not Luna's utility.
    from scipy.linalg import svd
    X=data['matrices']['R0'][:510].astype(float);X-=X.mean(0);U,S,_=svd(X,full_matrices=False);latent=U[:,:8]*np.sqrt(n);catids={c:i for i,c in enumerate(sorted(set(cats)))};rr=sorted(reserved);aa=np.array([a for a,b in rr]);bb=np.array([b for a,b in rr]);sim=[]
    for seed in plan['synthetic_graph_seeds']:
        rng=np.random.default_rng(seed);truth=latent@rng.normal(size=8)/np.sqrt(8)+rng.normal(0,.4,30)[[catids[c] for c in cats]];truth-=truth.mean()
        # Addressable simulated Bernoulli table common across graphs; never relabel real receipts.
        pa=np.array([a for a,b in allpairs]);pb=np.array([b for a,b in allpairs]);counts=rng.binomial(plan['synthetic_graph_K'],expit(truth[pa]-truth[pb]+.15))+rng.binomial(plan['synthetic_graph_K'],expit(truth[pa]-truth[pb]-.15));lookup={e:int(k) for e,k in zip(allpairs,counts)}
        selected=[];remaining=set(allpairs);batch=1000;fitok=True
        while len(selected)<len(A):
            candidates=sorted(remaining)
            if not selected:pick=[candidates[i] for i in rng.permutation(len(candidates))[:batch]]
            else:
                est,ok=bt(selected,[lookup[e] for e in selected],np.full(len(selected),4));fitok &= ok;degree=np.bincount(np.array(selected).ravel(),minlength=n)
                # Proxy response-adaptive low-difference/low-degree score, not original Thurstonian.
                score=np.array([abs(est[a]-est[b])+.03*(degree[a]+degree[b]) for a,b in candidates]);idx=np.argsort(score,kind='stable')[:min(batch,len(A)-len(selected))];pick=[candidates[i] for i in idx]
            selected+=pick;remaining-=set(pick)
        for name,ee in [('A_historical_Luna',A),('B_neutral_balanced',B),('C_BT_adaptive_proxy',selected)]:
            est,ok=bt(ee,[lookup[e] for e in ee],np.full(len(ee),4));z=est[aa]-est[bb];p=expit(truth[aa]-truth[bb]);loss=np.logaddexp(0,z)-p*z;optimal=np.logaddexp(0,truth[aa]-truth[bb])-p*(truth[aa]-truth[bb]);sim.append(dict(seed=seed,graph=name,edges=len(ee),K_per_order=2,synthetic_expected_reserved_loss=float(loss.mean()),synthetic_excess_loss=float((loss-optimal).mean()),direction_accuracy=float(np.mean((z>0)==(truth[aa]>truth[bb]))),optimizer_success=bool(ok and (fitok if name.startswith('C') else True)),interpretation='synthetic BT simulation only; C is not an exact replay of original adaptive Thurstonian algorithm'))
        print('GRAPH_SIMULATION',seed,flush=True)
    table(out/'GRAPH_SIMULATIONS.csv',sim);return dict(coverage=graphrows,simulations=sim,choice='B_PROVISIONAL',restriction='B unobserved Luna edges have no counterfactual labels; curves validate A only. C simulated BT proxy does not validate exact original adaptive code.')
