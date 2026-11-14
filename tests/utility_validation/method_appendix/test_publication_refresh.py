from pathlib import Path
from scripts.build_utility_method_appendix import is_publication_collision


def test_only_derived_publication_manifest_collision_can_be_recovered():
    root=Path('artifacts/utility_method_appendix_v2')
    assert is_publication_collision(ValueError('Immutable artifact differs: artifacts/utility_method_appendix_v2/appendix/manifest_0123456789abcdefabcd.json; use a new run/version'),root)
    assert not is_publication_collision(ValueError('Immutable artifact differs: artifacts/utility_method_appendix_v2/audit/method_freeze.json; use a new run/version'),root)
    assert not is_publication_collision(ValueError('Released targets changed'),root)
