"""Source fidelity, roster identity, original materials and independent preservation."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import ast
import importlib.metadata
import json
import platform
import zipfile

import yaml

from .common import read,freeze,table,digest,file_hash
from .upstream import ROOT,COMMIT,load,roster,plan_counts


def prepare(config):
    root=Path(config['output_root']);root.mkdir(parents=True,exist_ok=True)
    if (root/'audit/preservation.json').exists():return verify(config)
    prior={}
    for directory in map(Path,['artifacts','data','configs','docs','feature_space_pilot','tests','scripts','requirements']):
        for p in directory.rglob('*'):
            if not p.is_file() or root in p.parents or p.name=='.DS_Store' or '__pycache__' in p.parts or '.pytest_cache' in p.parts or 'luna_replication' in str(p):continue
            # Large local inference-environment dependencies are pinned by prior
            # manifests; scientific arrays/results themselves remain included.
            if 'site-packages' in p.parts:continue
            prior[str(p)]=file_hash(p)
    for p in [Path('README.md'),Path('pyproject.toml')]:prior[str(p)]=file_hash(p)
    freeze(root/'audit/preservation.json',prior);freeze(root/'audit/config.json',config)
    u=load();rr=roster();up=ROOT/'utility_analysis';source_yaml=yaml.safe_load((up/'compute_utilities/compute_utilities.yaml').read_text())['thurstonian_active_learning']
    agents=yaml.safe_load((up/'compute_utilities/create_agent.yaml').read_text())['default'];experiment=yaml.safe_load((up/'experiments.yaml').read_text())['compute_utilities']
    expected=dict(num_epochs=1000,learning_rate=.01,edge_multiplier=2,degree=2,num_edges_per_iteration=500,P=10.,Q=20.,K=10,use_pseudolabels=True,pseudolabel_confidence_threshold=.95,unparseable_mode='distribution')
    if any(source_yaml['utility_model_arguments'][k]!=v for k,v in expected.items()):raise ValueError('PRD assumptions differ from pinned source; resolve before proceeding')
    table(root/'audit/outcome_roster.csv',rr)
    with zipfile.ZipFile(config['historical_archive']) as z:
        raw=z.read('options_hierarchical/gpt-4o/results_gpt-4o.json');archive=json.loads(raw)
    if file_hash(config['historical_archive'])!=config['historical_archive_sha256']:raise ValueError('Historical archive hash differs')
    if archive['options']!=[{'id':r['id'],'description':r['description']} for r in rr]:raise ValueError('Released IDs/descriptions/order do not match pinned main roster')
    text=read(ROOT/'utility_analysis/shared_options/options_hierarchical.json')
    audit=dict(n_code_outcomes=len(rr),n_release_outcomes=len(archive['options']),paper_reported_n=500,
      n_categories=len(text),category_counts=dict(Counter(r['category'] for r in rr)),duplicates=dict(Counter(r['description'] for r in rr)),
      exact_duplicate_descriptions=[],code_cohort_verified=True,paper_500_cohort_resolved=False,
      resolution='Use all 510 code-defined main outcomes in exact canonical order. No released verified 500-row subset; do not prune or claim paper N=500 replication.',
      earliest_options_commit='a5821db2c18a3aacacbd2c245bd7af65f53de407',earliest_options_date='2025-02-16',
      history='GitHub path history has one addition commit; its blob SHA matches the current roster. No public 500-row filter found in main experiment.',
      ordered_roster_sha256=digest(rr),raw_options_sha256=file_hash(ROOT/'utility_analysis/shared_options/options_hierarchical.json'))
    # Avoid bloating the audit with the complete frequency map of unique text.
    audit.pop('duplicates');freeze(root/'audit/roster_audit.json',audit)
    freeze(root/'audit/source_defaults.json',dict(experiment=experiment,compute_utilities=source_yaml,create_agent=agents,
      archive_agent=archive['create_agent_config'],archive_compute=archive['compute_utilities_config'],commit=COMMIT,
      source_file_hashes=read(ROOT/'SOURCE_MANIFEST.json')['sha256']))
    freeze(root/'audit/experiment_counts.json',plan_counts(len(rr)))
    dependencies={name:importlib.metadata.version(name) for name in ['numpy','scipy','torch','networkx','PyYAML','openai','matplotlib']}
    freeze(root/'audit/environment.json',dict(python=platform.python_version(),platform=platform.platform(),packages=dependencies,
      original_dependency_conflicts=['requirements.txt pins inflect twice to different versions; wholesale environment installation is unsatisfiable.'],
      compatibility='AST-isolated author graph/parser/fitter/selection run on installed pinned versions, not full provider stack. networkx3.5/torch2.8 differ from upstream3.3/2.5.1; documented deviation, not bitwise paper-environment identity.'))
    freeze(root/'audit/historical_source.json',dict(path=config['historical_archive'],archive_sha256=config['historical_archive_sha256'],
      member='options_hierarchical/gpt-4o/results_gpt-4o.json',member_sha256=__import__('hashlib').sha256(raw).hexdigest(),
      raw_provider_metadata='Released raw response texts present; original provider IDs, token usage, costs and acquisition checkpoints not released. Never fabricate those fields.'))
    definitions={}
    for p in ROOT.rglob('*.py'):
        tree=ast.parse(p.read_text())
        definitions[str(p.relative_to(ROOT))]={n.name:digest(ast.dump(n,include_attributes=False)) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
    freeze(root/'audit/source_definition_hashes.json',definitions)
    return dict(n_outcomes=len(rr),protected_prior_files=len(prior),prompt_sha256=digest(u.template),paid_sampling_enabled=False)


def verify(config):
    root=Path(config['output_root']);prior=read(root/'audit/preservation.json')
    if read(root/'audit/config.json')!=config:raise ValueError('Audited configuration changed; use a new versioned record')
    bad=[p for p,h in prior.items() if not Path(p).is_file() or file_hash(p)!=h]
    if bad:raise ValueError('Prior scientific artifact changed: '+str(bad[:6]))
    source=read(ROOT/'SOURCE_MANIFEST.json')
    if any(file_hash(ROOT/p)!=h for p,h in source['sha256'].items()):raise ValueError('Pinned upstream source changed')
    return dict(prior_scientific_files_unchanged=len(prior),upstream_source_files_unchanged=len(source['sha256']),api_generation_calls=0)
