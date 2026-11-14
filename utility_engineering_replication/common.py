"""Small independent artifact helpers; no shared semantic-study state."""
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile

DEFAULT_ROOT=Path('artifacts/utility_engineering_luna_replication_v1')


def read(path):return json.loads(Path(path).read_text())


def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(x):
    import numpy as np
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def freeze(path,x):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);data=canonical(native(x))+'\n'
    if p.exists():
        if p.read_text()!=data:raise ValueError('Immutable artifact differs; use a new run: '+str(p))
    else:
        fd,name=tempfile.mkstemp(prefix=p.name+'.',dir=p.parent)
        try:
            with os.fdopen(fd,'w') as f:f.write(data);f.flush();os.fsync(f.fileno())
            try:os.link(name,p)
            except FileExistsError:
                if p.read_text()!=data:raise ValueError('Concurrent immutable artifact differs: '+str(p))
        finally:os.unlink(name)
    return digest(native(x))


def table(path,rows,fields=None):
    rows=list(rows);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(rows[0])
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:canonical(native(v)) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})
