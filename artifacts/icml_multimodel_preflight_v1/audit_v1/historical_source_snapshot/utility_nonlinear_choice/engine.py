"""Training-partition-only transforms and equivariant independent-option scorers."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import PCA,TruncatedSVD
import torch
from .common import digest


def loss(eta,k,n):return np.logaddexp(0,np.asarray(eta))-np.asarray(k)/np.maximum(n,1)*np.asarray(eta)

def weights(a,b,n):
    groups={}
    for i,(x,y) in enumerate(zip(a,b)):groups.setdefault((int(x),int(y)),[]).append(i)
    w=np.zeros(len(a))
    for ii in groups.values():
        den=np.sum(n[ii])
        if den>0:w[ii]=n[ii]/den
    return w/max(np.sum(w),1)

class Transform:
    def __init__(self,kind,dim,binary=False):self.kind=kind;self.dim=dim;self.binary=binary
    def fit(self,source,train):
        self.training_ids=sorted(set(map(int,train)));ids=self.training_ids;self.reducer=None
        if self.kind=='bow':
            args=dict(ngram_range=(1,2),lowercase=True,min_df=1,token_pattern=r'(?u)\b\w\w+\b')
            self.vectorizer=CountVectorizer(**args,binary=True,dtype=np.float64) if self.binary else TfidfVectorizer(**args,sublinear_tf=True,norm='l2',dtype=np.float64)
            x=self.vectorizer.fit_transform([source[i] for i in ids]);self.vocabulary=self.vectorizer.vocabulary_
            if self.dim:
                d=min(self.dim,x.shape[1]-1,x.shape[0]-1);self.reducer=TruncatedSVD(max(1,d),random_state=981,n_iter=7);x=self.reducer.fit_transform(x)
        else:
            x=np.asarray(source)[ids].astype(float)
            if self.dim:
                d=min(self.dim,x.shape[0]-1,x.shape[1]);self.reducer=PCA(d,svd_solver='randomized',random_state=981);x=self.reducer.fit_transform(x)
        if not sparse.issparse(x):self.mean=np.asarray(x.mean(0));self.scale=np.asarray(x.std(0));self.scale[self.scale<1e-8]=1
        else:self.mean=None;self.scale=None
        self.output_dim=x.shape[1]
        return self
    def apply(self,source):
        x=self.vectorizer.transform(source) if self.kind=='bow' else np.asarray(source,dtype=float)
        if self.reducer is not None:x=self.reducer.transform(x)
        if self.scale is not None:x=(x-self.mean)/self.scale
        return x
    def validate_training(self,ids):
        if sorted(set(ids))!=self.training_ids:raise ValueError('Transform leakage: training IDs differ')
    def metadata(self):
        out=dict(kind=self.kind,requested_dim=self.dim,output_dim=self.output_dim,training_ids=self.training_ids,binary=self.binary)
        if self.kind=='bow':
            names=self.vectorizer.get_feature_names_out().tolist();out.update(vocabulary=names,feature_order_sha256=digest(names),idf=None if self.binary else self.vectorizer.idf_.tolist())
        out['mean']=None if self.mean is None else self.mean.tolist();out['scale']=None if self.scale is None else self.scale.tolist()
        return out


def fit_linear(x,a,b,q,k,n,penalty=.01,**kwargs):
    X=x[a]-x[b];X=sparse.hstack([X,sparse.csr_matrix(np.asarray(q)[:,None])],format='csr') if sparse.issparse(X) else np.column_stack([X,q]);w=weights(a,b,n);y=k/np.maximum(n,1);d=X.shape[1];pen=np.r_[np.full(d-1,penalty),.001]
    def objective(t):
        z=np.asarray(X@t).ravel();l=np.dot(w,np.logaddexp(0,z)-y*z)+np.dot(pen,t*t)/2;g=np.asarray(X.T@(w*(expit(z)-y))).ravel()+pen*t;return l,g
    r=minimize(objective,np.zeros(d),jac=True,method='L-BFGS-B',options=dict(maxiter=1000,ftol=1e-12,gtol=1e-7,maxls=40));l,g=objective(r.x)
    return dict(type='linear',theta=r.x.tolist(),parameter_count=d,penalty=penalty,finite=bool(np.isfinite(r.fun)),converged=bool(r.success),gradient=float(abs(g).max()),iterations=int(r.nit),message=str(r.message),objective=float(l))

class Net(torch.nn.Module):
    def __init__(self,d,width):
        super().__init__();self.hidden=torch.nn.Linear(d,width,dtype=torch.float64);self.output=torch.nn.Linear(width,1,bias=False,dtype=torch.float64);self.gamma=torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
    def score(self,x):return self.output(torch.relu(self.hidden(x))).ravel()

def model_from_record(m):
    net=Net(m['input_dim'],m['width']);net.load_state_dict({k:torch.tensor(v,dtype=torch.float64) for k,v in m['state'].items()});return net

def fit_neural(x,a,b,q,k,n,width=16,seed=1103,epochs=120,penalty=.01,validation=None,patience=15,**kwargs):
    torch.manual_seed(seed);x=torch.as_tensor(np.asarray(x),dtype=torch.float64);a=torch.as_tensor(a,dtype=torch.long);b=torch.as_tensor(b,dtype=torch.long);q=torch.as_tensor(q,dtype=torch.float64);y=torch.as_tensor(k/np.maximum(n,1),dtype=torch.float64);w=torch.as_tensor(weights(a.numpy(),b.numpy(),n),dtype=torch.float64)
    net=Net(x.shape[1],width);opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=penalty);best=float('inf');state=None;bad=0;history=[];check=None;finite=True
    for ep in range(epochs):
        opt.zero_grad();s=net.score(x);eta=s[a]-s[b]+net.gamma*q;l=torch.sum(w*(torch.nn.functional.softplus(eta)-y*eta));l.backward();grad=max(float(p.grad.abs().max()) for p in net.parameters());finite=bool(np.isfinite(float(l.detach())) and np.isfinite(grad))
        if not finite:break
        if check is None:
            p=net.gamma;g=float(p.grad);old=p.detach().clone();h=1e-5
            with torch.no_grad():
                p.copy_(old+h);s=net.score(x);z=s[a]-s[b]+p*q;lp=float(torch.sum(w*(torch.nn.functional.softplus(z)-y*z)))
                p.copy_(old-h);s=net.score(x);z=s[a]-s[b]+p*q;lm=float(torch.sum(w*(torch.nn.functional.softplus(z)-y*z)));p.copy_(old)
            check=abs((lp-lm)/(2*h)-g)
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.);opt.step()
        with torch.no_grad():
            if validation is not None:
                va,vb,vq,vk,vn=validation;vs=net.score(x).numpy();ve=vs[va]-vs[vb]+float(net.gamma)*vq;val=float(np.dot(weights(va,vb,vn),loss(ve,vk,vn)))
            else:val=float(l.detach())
        history.append(dict(epoch=ep+1,loss=float(l.detach()),validation=val,gradient=grad))
        if val<best-1e-5:best=val;state={k:v.detach().clone() for k,v in net.state_dict().items()};bestep=ep+1;bad=0
        else:bad+=1
        if validation is not None and bad>=patience:break
    if validation is not None and state:net.load_state_dict(state)
    # Fixed-epoch final refit never uses final-test labels or a final-test checkpoint.
    m=dict(type='neural',input_dim=x.shape[1],width=width,state={k:v.detach().numpy().tolist() for k,v in net.state_dict().items()},parameter_count=sum(p.numel() for p in net.parameters()),seed=seed,penalty=penalty,finite=finite,converged=False,termination='training-validation patience' if validation is not None and bad>=patience else 'fixed epoch budget; no first-order convergence claim',epochs=len(history),best_epoch=bestep if validation is not None else len(history),gradient=history[-1]['gradient'],gradient_check_error=float(check),history=history,parameter_norm=float(np.sqrt(sum(float((p*p).sum().detach()) for p in net.parameters()))))
    return m

def scores(m,x):
    if m['type']=='linear':return np.asarray(x@np.asarray(m['theta'][:-1])).ravel(),float(m['theta'][-1])
    with torch.no_grad():net=model_from_record(m);return net.score(torch.as_tensor(x,dtype=torch.float64)).numpy(),float(net.gamma)

def logits(m,x,a,b,q):
    s,g=scores(m,x);return s[a]-s[b]+g*q

def predict(m,x,a,b,q):return expit(logits(m,x,a,b,q))

def metrics(eta,k,n,a,b):
    w=weights(a,b,n);p=expit(eta);y=k/np.maximum(n,1);ll=loss(eta,k,n);br=y*(1-p)**2+(1-y)*p**2;agg={}
    for i,(aa,bb) in enumerate(zip(a,b)):agg.setdefault((int(aa),int(bb)),[]).append(i)
    correct=[]
    for ii in agg.values():
        den=sum(n[ii]);s=sum(k[ii]);pp=float(np.dot(p[ii],n[ii])/max(den,1))
        if den and s!=den/2:correct.append((pp>.5)==(s>den/2))
    ece=0
    for j in range(10):
        mask=(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))
        if w[mask].sum()>0:ece+=abs(np.dot(w[mask],p[mask]-y[mask]))
    extreme=(p<.01)|(p>.99)
    return dict(log_loss=float(w@ll),response_weighted_log_loss=float(n@ll/max(sum(n),1)),brier=float(w@br),majority_accuracy=float(np.mean(correct)) if correct else None,ECE=float(ece),valid_responses=int(sum(n)),edges=len(agg),extreme_rows=int(extreme.sum()),central_log_loss=float(w[~extreme]@ll[~extreme]/max(w[~extreme].sum(),1e-30)),extreme_log_loss=None if not extreme.any() else float(w[extreme]@ll[extreme]/max(w[extreme].sum(),1e-30)))
