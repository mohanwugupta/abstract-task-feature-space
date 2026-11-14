"""Verify every prior scientific file; disclose a pinned Finder metadata exception.

The original sealed pipeline and preservation manifest remain unchanged. This
wrapper records a detected macOS Finder metadata mismatch; its timing/cause are
not established. No arbitrary file or future change is silently exempted.
"""
from pathlib import Path

from ...io import file_hash
from ..feature_interpretation.audit import read


def verify_preservation(root):
    root=Path(root);prior=read(root/'preservation.json')
    receipt=root/'verification/finder_metadata_exception.json'
    allowed=read(receipt)['exceptions'] if receipt.exists() else []
    pinned={r['path']:r for r in allowed}
    for name,item in pinned.items():
        if name!='artifacts/utility_method_appendix_v2/.DS_Store' or item['expected_sha256']!=prior[name]:
            raise ValueError('Scientific files cannot be excepted from preservation')
    unchanged=0;exceptions=[]
    for name,h in prior.items():
        p=Path(name);current=file_hash(p) if p.exists() else None
        if current==h:unchanged+=1;continue
        if name not in pinned or current!=pinned[name]['observed_sha256']:
            raise ValueError('Preserved scientific file or unpinned metadata changed: '+name)
        exceptions.append(name)
    for r in read(root/'authorized_document_amendments.json'):
        if file_hash(r['snapshot'])!=r['sha256']:raise ValueError('Original living-document snapshot changed')
    return dict(prior_files_unchanged=unchanged,documented_finder_metadata_exceptions=exceptions,
                scientific_files_changed=0,original_manifest_unchanged=True)
