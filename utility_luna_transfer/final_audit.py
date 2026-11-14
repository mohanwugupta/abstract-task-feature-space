"""Receipt/provenance verification separate from predictive scoring."""
from .inputs import ROOT,sha,read,freeze,verify_files


def freeze_receipts():
    from .generation import Journal
    budget=Journal(ROOT/'corpus510/budget',cap=200,approved=200,live=False).report()
    if budget['complete']!=660 or budget['reserved_or_unknown_usd']!=0:raise ValueError('Full successful baseline corpus not yet available')
    files={str(p):sha(p) for p in (ROOT/'corpus510/generation_receipts').rglob('*') if p.is_file()}
    for p in (ROOT/'corpus510/budget').rglob('*'):
        if p.is_file() and p.suffix!='.lock':files[str(p)]=sha(p)
    freeze(ROOT/'corpus510/GENERATION_RECEIPT_MANIFEST.json',dict(files=files,paid_calls=660,budget=budget))
    return len(files)


def verify_receipts():
    m=read(ROOT/'corpus510/GENERATION_RECEIPT_MANIFEST.json');return dict(files_verified=verify_files(m['files']),paid_calls=m['paid_calls'],budget=m['budget'])
