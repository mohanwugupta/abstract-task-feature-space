from .core import *
from .readout import arrays,fit,predict
import time
from sklearn.feature_extraction.text import TfidfVectorizer

def owner(edge,folds):
    h=hashlib.sha256(json.dumps(edge['pair_id']).encode()).hexdigest();endpoint=edge['a'] if int(h[:8],16)%2==0 else edge['b'];return folds[str(endpoint)]

def run(source,out,data,plan):
    curves=out/'learning_curves';curves.mkdir();mapping=data['folds']['outcome_category_fold'];train=data['train'];texts=[r['text'] for r in data['outcomes'][:510]];cats=[r['category'] for r in data['outcomes'][:510]]
    source=[r for r in data['outcomes'] if r['source_partition']=='source'];catnames=sorted(set(cats));ci={x:i for i,x in enumerate(catnames)}
    for e in data['reserved']:
        if owner(e,mapping)!=e['owner_fold']:raise ValueError('Category owner rule parity failed')
    validation=sorted(train,key=lambda e:e['pair_id']);a,b,q,k,n=arrays(validation,K=10,seed=0);ka=np.array([ci[cats[e['a']]] for e in validation]);kb=np.array([ci[cats[e['b']]] for e in validation]);ns=n.reshape(-1,2).sum(1);ks=k.reshape(-1,2).sum(1)
    index={e['pair_id']:i for i,e in enumerate(validation)};predictions={};logs=[];start=time.monotonic()
    reps=['R0','R1','R2','length','numeric_tfidf'];xbase={r:data['matrices'][r][:510].astype(float) for r in reps[:3]};xbase['length']=np.log1p(np.array([len(t) for t in texts]))[:,None]
    for seed in plan['refit_seeds']:
        for budget in plan['source_edge_budgets_per_outer_fit']:
            for K in plan['response_K_per_orientation']:
                for rep in reps:predictions[(seed,str(budget),K,rep)]=np.full((len(validation),2),np.nan)
            for fold in range(5):
                pool=[e for e in train if mapping[str(e['a'])]!=fold and mapping[str(e['b'])]!=fold];pool=sorted(pool,key=lambda e:hashlib.sha256(f"edges:{seed}:{e['pair_id']}".encode()).hexdigest());selected=pool if budget=='all_available' else pool[:min(int(budget),len(pool))]
                val=[e for e in validation if owner(e,mapping)==fold];va,vb,vq,vk,vn=arrays(val,K=10,seed=0);val_index=[index[e['pair_id']] for e in val]
                for K in plan['response_K_per_orientation']:
                    aa,bb,qq,kk,nn=arrays(selected,K=K,seed=seed);ids=sorted(set(aa[nn>0])|set(bb[nn>0]));assert not any(mapping[str(i)]==fold for i in ids)
                    for rep in reps:
                        t=time.monotonic()
                        if rep=='numeric_tfidf':
                            vectorizer=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',sublinear_tf=True,dtype=np.float64);vectorizer.fit([texts[i] for i in ids]);x=vectorizer.transform(texts)
                        else:x=xbase[rep]
                        m=fit(x,aa,bb,qq,kk,nn,penalty=plan['audit_curve_penalty']);eta=predict(m,x,va,vb,vq);predictions[(seed,str(budget),K,rep)][val_index]=eta.reshape(-1,2)
                        logs.append(dict(seed=seed,edge_budget=str(budget),actual_training_edges=len(selected),actual_valid_source_judgments=int(nn.sum()),K=K,fold=fold,representation=rep,converged=m['converged'],gradient=m['gradient'],iterations=m['iterations'],seconds=time.monotonic()-t,validation_edges=len(val),training_outcomes=len(ids),test_label_use=False,penalty=plan['audit_curve_penalty']))
                        if not m['converged'] or m['gradient']>1e-5:print('OPTIMIZER_FLAG',logs[-1],flush=True)
                print('CURVE_FOLD',seed,budget,fold,'fits',len(logs),'seconds',round(time.monotonic()-start,1),flush=True)
    rng=np.random.default_rng(plan['bootstrap_seed']);mult=rng.multinomial(len(catnames),np.full(len(catnames),1/len(catnames)),size=plan['bootstrap_draws']);w=np.where(ka[None,:]==kb[None,:],mult[:,ka],mult[:,ka]*mult[:,kb]).astype(float)
    curves_rows=[];all_losses={};perseed=[];boot={}
    from scipy.special import expit
    for budget in plan['source_edge_budgets_per_outer_fit']:
        for K in plan['response_K_per_orientation']:
            for rep in reps:
                losses=[];briers=[];correct=[];conf=[]
                for seed in plan['refit_seeds']:
                    eta=predictions[(seed,str(budget),K,rep)]
                    if not np.isfinite(eta).all():raise ValueError('Incomplete CV prediction ownership')
                    p=expit(eta);ll=(np.logaddexp(0,eta)*n.reshape(-1,2)-k.reshape(-1,2)*eta).sum(1);br=(k.reshape(-1,2)*(1-p)**2+(n.reshape(-1,2)-k.reshape(-1,2))*p*p).sum(1)
                    pp=(p*n.reshape(-1,2)).sum(1)/ns;resolved=2*ks!=ns;acc=np.where(pp==.5,.5,((pp>.5)==(2*ks>ns)).astype(float));losses.append(ll);briers.append(br);correct.append(acc);conf.append((np.maximum(p,1-p)*n.reshape(-1,2)).sum(1)/ns)
                    perseed.append(dict(representation=rep,edge_budget=str(budget),K=K,seed=seed,log_loss=float(ll.sum()/ns.sum()),brier=float(br.sum()/ns.sum()),direction_majority_accuracy=float(acc[resolved].mean()),mean_confidence=float(np.mean(conf[-1])),validation_edges=len(validation),validation_valid=int(ns.sum())))
                ll=np.mean(losses,axis=0);br=np.mean(briers,axis=0);all_losses[str(budget),K,rep]=ll
                sampled=(w@ll)/(w@ns);boot[str(budget),K,rep]=sampled
                values=[r['log_loss'] for r in perseed if r['representation']==rep and r['edge_budget']==str(budget) and r['K']==K]
                row=dict(representation=rep,edge_budget=str(budget),K_per_orientation=K,sourceCV_log_loss=float(ll.sum()/ns.sum()),loss_lo=float(np.quantile(sampled,.025)),loss_hi=float(np.quantile(sampled,.975)),response_and_edge_seed_SD=float(np.std(values,ddof=1)),seed_repetitions=len(values),brier=float(br.sum()/ns.sum()),direction_majority_accuracy=float(np.mean(correct,axis=0)[resolved].mean()),confidence=float(np.mean(conf)),validation_edges=len(validation),validation_judgments=int(ns.sum()),uncertainty='fixed-refit-replicate category pigeonhole bootstrap; not full training uncertainty')
                curves_rows.append(row)
    comparisons=[];eligible=[]
    for K in plan['response_K_per_orientation']:
        passing=True
        for rep in ['R0','R1','R2']:
            delta=boot['all_available',K,rep]-boot['all_available',10,rep];hi=float(np.quantile(delta,.975));passing&=hi<=.01;comparisons.append(dict(representation=rep,K=K,edge_budget='all_available',delta_loss=float((all_losses['all_available',K,rep]-all_losses['all_available',10,rep]).sum()/ns.sum()),lo=float(np.quantile(delta,.025)),hi=hi,margin=.01,passes=hi<=.01))
        if K>=2 and passing:eligible.append(K)
    selectedK=min(eligible) if eligible else 10;selected_budget='all_available'
    for budget in plan['source_edge_budgets_per_outer_fit']:
        passing=True
        for rep in ['R0','R1','R2']:
            delta=boot[str(budget),selectedK,rep]-boot['all_available',10,rep];hi=float(np.quantile(delta,.975));passing&=hi<=.02;comparisons.append(dict(representation=rep,K=selectedK,edge_budget=str(budget),delta_loss=float((all_losses[str(budget),selectedK,rep]-all_losses['all_available',10,rep]).sum()/ns.sum()),lo=float(np.quantile(delta,.025)),hi=hi,margin=.02,passes=hi<=.02))
        if passing:selected_budget=str(budget);break
    table(curves/'CURVES.csv',curves_rows);table(curves/'PER_SEED.csv',perseed);table(curves/'FIT_LOG.csv',logs);table(curves/'PAIRED_DESIGN_COMPARISONS.csv',comparisons)
    np.savez_compressed(curves/'CV_FROZEN_PREDICTIONS.npz',**{'|'.join(map(str,key)):v for key,v in predictions.items()})
    result=dict(source_only=True,factorial_labels_used=False,reserved_labels_used=False,K_candidate=selectedK,edge_budget_candidate=selected_budget,validity_scope='Luna historical adaptive graph A only; same frozen common representations; not a guarantee for other targets or unobserved graph B',fits=len(logs),optimizer_flags=sum(not r['converged'] or r['gradient']>1e-5 for r in logs),seconds=time.monotonic()-start,CI='999 category endpoint multiplicity resamples on averaged per-refit loss;2 seeds capture combined response/edge-subset variation, not independent model training populations',fixed_penalty_caveat='0.01 chosen before curves, no inherited full-data tuning; comparable to proposed fixed protocol, not a retuned historical estimator')
    write(curves/'DESIGN_SELECTION.json',result);return result
