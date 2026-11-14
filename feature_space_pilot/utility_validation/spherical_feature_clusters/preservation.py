"""Extend the original snapshot with inherited historical pins and other runs.

No scientific file is exempted. The initial manifest/source-code seal stays
unchanged. Historical pins prove additional old artifacts still have their
earlier bytes; a separate, explicitly dated coverage extension protects other
pre-existing artifact directories without misrepresenting it as the initial
snapshot.
"""
from datetime import datetime,timezone
from pathlib import Path

from ...io import file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read
from .inputs import verify_preservation as initial_preservation


def extend(config):
    root=Path(config['output_root']);primary=read(root/'audit/preservation.json');extra={};historical=0
    inherited=read(Path(config['attribution_root'])/'audit/preservation.json')
    for name,h in inherited.items():
        if name not in primary and Path(name).name!='.DS_Store':
            if file_hash(name)!=h:raise ValueError('Historical pin differs: '+name)
            extra[name]=h;historical+=1
    other=0
    for p in Path('artifacts').rglob('*'):
        if not p.is_file() or root in p.parents or p.name=='.DS_Store' or '__pycache__' in p.parts:continue
        name=str(p)
        if name not in primary and name not in extra:extra[name]=file_hash(p);other+=1
    receipt=dict(created_at=datetime.now(timezone.utc).isoformat(),files=extra,
         historical_pins_verified=historical,additional_old_artifact_inventory=other,
         timing='Post-semantic-seal coverage extension; initial snapshot retained. Inherited historical hashes checked before accepting extra pins. Other old artifact directories inventoried now; not claimed as a start-of-run snapshot.',
         scientific_exceptions=0,os_metadata_excluded='.DS_Store')
    freeze(root/'audit/preservation_extension.json',receipt);return receipt


def verify_preservation(config):
    result=initial_preservation(config);root=Path(config['output_root']);p=root/'audit/preservation_extension.json'
    if p.exists():
        receipt=read(p);changed=[name for name,h in receipt['files'].items() if not Path(name).is_file() or file_hash(name)!=h]
        if changed:raise ValueError('Extended historical artifact changed: '+str(changed[:5]))
        result.update(scientific_files_unchanged=result['scientific_files_unchanged']+len(receipt['files']),
                      inherited_historical_pins=receipt['historical_pins_verified'],coverage_extension_disclosed=True)
    return result
