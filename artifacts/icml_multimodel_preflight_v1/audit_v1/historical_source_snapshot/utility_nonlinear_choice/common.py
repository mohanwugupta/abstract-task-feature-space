from pathlib import Path
import csv,os,sys,importlib.metadata,time,json
import numpy as np
from utility_context_experiment_a.common import read,freeze,table,sha,digest,verify_seal,forbid_network
ROOT=Path(os.environ.get('LUNA_NONLINEAR_OUTPUT_ROOT','artifacts/utility_nonlinear_choice_v1'))
SOURCE=Path('artifacts/utility_engineering_luna_replication_v3')
REP=Path('artifacts/utility_representation_robustness_v1')
CTX=Path('artifacts/utility_context_experiment_a_v1')
DIAG=Path('artifacts/utility_context_experiment_a_diagnostics_v1')
CAN=Path('artifacts/utility_context_consistency_v1')
SEEDS=[1103,2207]
REPS=['R0_dense','R1_dense','R2_dense','R0_bow','R1_bow','R2_bow']
BOOT=1999

def offline():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');forbid_network()
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)

def rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def save(name,x):return freeze(ROOT/name,x)
def csvsave(name,x):
    x=list(x);fields=list(dict.fromkeys(k for r in x for k in r));return table(ROOT/name,x,fields=fields)
def write(name,s):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_text()!=s:raise ValueError('Immutable output differs: '+str(p))
    p.write_text(s)
def seal(name,paths):return save(name,dict(files={str(p):sha(p) for p in sorted(set(paths))}))
def log(name,s):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(s+'\n')
def mc(k,n):
    from scipy.stats import beta
    return dict(events=int(k),draws=n,rate=k/n,interval95=[0 if k==0 else float(beta.ppf(.025,k,n-k+1)),1 if k==n else float(beta.ppf(.975,k+1,n-k))])
