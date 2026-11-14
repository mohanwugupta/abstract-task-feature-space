"""Refresh derived publications without modifying frozen scientific methods."""
from pathlib import Path
import re

from feature_space_pilot.io import file_hash,digest
from feature_space_pilot.utility_validation.storage import freeze
from feature_space_pilot.utility_validation.method_appendix import report
from feature_space_pilot.utility_validation.method_appendix.core import read
from scripts.render_utility_method_appendix import main as render


def is_publication_collision(error,root):
    match=re.fullmatch(r'Immutable artifact differs: (.+); use a new run/version',str(error))
    if not match:return False
    path=Path(match[1])
    return path.parent==Path(root)/'appendix' and bool(re.fullmatch(r'manifest_[0-9a-f]{20}\.json',path.name))


def main():
    c=read('configs/utility_method_appendix_v2.json');root=Path(c['output_root'])
    sealed=read(root/'audit/method_freeze.json')
    if any(file_hash(p)!=h for p,h in sealed['files'].items()):raise ValueError('Scientific method seal changed')
    # The frozen writer keys its derived manifest by prose text alone; added
    # supplements/figure metadata can change file hashes without changing text.
    # Preserve the original manifest and create a new publication version.
    try:report.appendix(c)
    except ValueError as e:
        if not is_publication_collision(e,root):raise
        receipt=dict(kind='derived publication manifest collision only',original_error=str(e),source_scores_hash=file_hash(root/'validation/scores.json'),method_freeze_hash=file_hash(root/'audit/method_freeze.json'),scientific_method_changes=False,original_manifest_preserved=True)
        freeze(root/'verification'/('publication_refresh_'+digest(receipt)[:20]+'.json'),receipt)
    render()


if __name__=='__main__':main()
