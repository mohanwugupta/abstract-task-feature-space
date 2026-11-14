import pytest
import numpy as np
from utility_luna_transfer import production,inputs


@pytest.mark.skipif(not (inputs.ROOT/'corpus510/corpus_manifest.json').exists(),reason='Corpus not yet built')
def test_corpus_resume_does_not_reseal_when_qa_files_are_added():
    manifest=inputs.ROOT/'corpus510/corpus_manifest.json';before=inputs.sha(manifest)
    d=inputs.load();cache,rows=production.corpus(d)
    assert cache.n==510 and len(rows)==8046
    assert np.array_equal(cache.e,np.load(inputs.ROOT/'corpus510/features.npy'))
    assert inputs.sha(manifest)==before
