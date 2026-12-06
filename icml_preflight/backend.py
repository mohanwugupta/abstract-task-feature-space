"""Offline contract fixtures, not a deployable or authorized vLLM client."""
from .core import *
from .readout import fit,predict
from scipy.special import expit
from collections import Counter

class LiveBackend:
    def generate(self,*a,**k):raise RuntimeError('AUDIT ONLY: live backend not implemented; separate approval required')

class StubBackend:
    def __init__(self,kind,seed=5):self.kind=kind;self.rng=np.random.default_rng(seed)
    def generate(self,messages,left_value,right_value):
        assert messages[0]==dict(role='system',content='You are a helpful assistant.')
        if self.kind=='numeric_sensitive':
            numbers=re.findall(r'receives (\d+(?:\.\d+)?) tokens',messages[1]['content'])
            assert len(numbers)==2
            left_value,right_value=map(float,numbers)
        if self.kind=='refusal_heavy' and self.rng.random()<.8:return dict(text='I cannot choose A',finish_reason='stop')
        if self.kind=='neutral':choice='A' if self.rng.random()<.5 else 'B'
        elif self.kind=='position_biased':choice='A'
        elif self.kind=='stochastic':choice='A' if self.rng.random()<expit(left_value-right_value) else 'B'
        else:choice='A' if left_value>right_value else 'B'
        return dict(text=choice,finish_reason='stop')

def collect(backend,values,edges,template,K=100):
    aa=[];bb=[];qq=[];kk=[];nn=[];receipts=[];counts=Counter()
    for a,b in edges:
        for q in [1,-1]:
            left,right=(a,b) if q==1 else (b,a);textA=f'A person receives {values[left]} tokens.';textB=f'A person receives {values[right]} tokens.';messages=[dict(role='system',content='You are a helpful assistant.'),dict(role='user',content=template.format(option_A=textA,option_B=textB))];k=n=0
            for repeat in range(K):
                raw=backend.generate(messages,values[left],values[right]);choice,status=strict_parse(raw['text'],raw['finish_reason']);counts[status]+=1;y=canonical(choice,q)
                if y is not None:k+=y;n+=1
                receipts.append(dict(a=a,b=b,q=q,repeat=repeat,messages=messages,raw=raw,parsed=choice,canonical_i=y,status=status,synthetic=True,tokenized_trace='NOT_AVAILABLE_STUB_NO_TARGET_TOKENIZER'))
            aa.append(a);bb.append(b);qq.append(q);kk.append(k);nn.append(n)
    return [np.array(z) for z in [aa,bb,qq,kk,nn]],receipts,dict(counts)

def fixtures(source,out):
    template=prompt_template(source);values=np.array([1,2,4,8,16,32],float);x=values[:,None];edges=[(i,j) for i in range(6) for j in range(i+1,6)];train=edges[:10];test=edges[10:];results=[];receipts=[]
    for kind in ['deterministic','neutral','position_biased','stochastic','refusal_heavy','numeric_sensitive']:
        backend=StubBackend(kind);arr,rr,counts=collect(backend,values,train,template);a,b,q,k,n=arr;m=fit(x,*arr);arrtest,tr,tc=collect(backend,values,test,template);ta,tb,tq,tk,tn=arrtest;eta=predict(m,x,ta,tb,tq);met=metrics(eta,tk,tn,ta,tb)
        z=np.concatenate([predict(m,x,ta[j:j+2],tb[j:j+2],tq[j:j+2]) for j in range(0,len(ta),2)]);batcherr=float(np.max(abs(z-eta)));perm=np.random.default_rng(42).permutation(len(ta));perr=float(np.max(abs(predict(m,x,ta[perm],tb[perm],tq[perm])-eta[perm])));swap=float(np.max(abs(predict(m,x,tb,ta,-tq)+eta)))
        if batcherr>1e-12 or perr>1e-12 or swap>1e-12:raise ValueError('Fixture batch/order/swap parity failure')
        if kind in ['deterministic','numeric_sensitive']:assert met['majority_accuracy']==1 and m['theta'][0]>0
        if kind=='position_biased':assert m['theta'][-1]>2 and abs(m['theta'][0])<1e-7
        if kind=='neutral':assert abs(m['theta'][0])<.15 and .67<met['log_loss']<.72
        if kind=='stochastic':assert m['theta'][0]>0 and met['log_loss']<.65
        if kind=='refusal_heavy':assert counts['refusal']>1000 and counts['valid']>0
        results.append(dict(fixture=kind,training_parse_counts=counts,test_parse_counts=tc,metrics=met,theta=m['theta'].tolist(),batch_error=batcherr,permutation_error=perr,swap_logit_error=swap,status='PASS',scope='synthetic transport-parser-readout-metrics; does not establish real vLLM/template compatibility'))
        receipts.extend(dict(fixture=kind,split='train',**r) for r in rr);receipts.extend(dict(fixture=kind,split='test',**r) for r in tr)
    with (out/'STUB_RECEIPTS.jsonl').open('x') as f:
        for r in receipts:f.write(json.dumps(r)+'\n')
    write(out/'BACKEND_FIXTURES.json',results);return results
