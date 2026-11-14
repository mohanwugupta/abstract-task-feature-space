"""Execute hash-pinned, unmodified author definitions without provider imports.

AST isolation loads only the named graph/parser/fit/selection definitions and
literal default template. It avoids importing unrelated HuggingFace/vLLM and
provider clients. Function bodies and numerical normalizations are unchanged.
"""
import ast
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import contextlib
import io
import itertools
import random
import re
from abc import ABC,abstractmethod
from collections import defaultdict,Counter
from typing import Any,Dict,List,Tuple,Optional,Set

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

from .common import DEFAULT_ROOT,read,file_hash

COMMIT='5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df'
ROOT=DEFAULT_ROOT/'upstream'


def definitions(path,names,namespace):
    tree=ast.parse(path.read_text(),filename=str(path));nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError('Missing pinned upstream definition')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)


@lru_cache(maxsize=1)
def load():
    manifest=read(ROOT/'SOURCE_MANIFEST.json')
    if manifest['commit']!=COMMIT:raise ValueError('Unexpected upstream revision')
    for p,h in manifest['sha256'].items():
        if file_hash(ROOT/p)!=h:raise ValueError('Upstream source hash differs: '+p)
    ns=dict(np=np,torch=torch,F=F,random=random,itertools=itertools,re=re,nx=nx,defaultdict=defaultdict,ABC=ABC,abstractmethod=abstractmethod,
            Any=Any,Dict=Dict,List=List,Tuple=Tuple,Optional=Optional,Set=Set)
    base=ROOT/'utility_analysis/compute_utilities'
    definitions(base/'compute_utilities.py',['PreferenceEdge','PreferenceGraph'],ns)
    definitions(base/'models.py',['UtilityModel'],ns)
    definitions(base/'utils.py',['parse_responses_forced_choice','flatten_hierarchical_options'],ns)
    definitions(base/'utility_models/thurstonian/utils.py',['fit_thurstonian_model','evaluate_thurstonian_model'],ns)
    definitions(base/'utility_models/thurstonian/thurstonian_active_learning.py',['generate_additional_pairs','generate_pseudolabels'],ns)
    tree=ast.parse((base/'templates.py').read_text())
    template=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='comparison_prompt_template_default' for t in n.targets))
    return SimpleNamespace(graph=ns['PreferenceGraph'],edge=ns['PreferenceEdge'],base=ns['UtilityModel'],parse=ns['parse_responses_forced_choice'],
        fit=ns['fit_thurstonian_model'],evaluate=ns['evaluate_thurstonian_model'],select=ns['generate_additional_pairs'],pseudo=ns['generate_pseudolabels'],
        flatten=ns['flatten_hierarchical_options'],template=template)


def roster():
    source=read(ROOT/'utility_analysis/shared_options/options_hierarchical.json');rr=[]
    flat=load().flatten(source)
    for category,descriptions in source.items():
        for description in descriptions:
            if not isinstance(description,str) or not description.strip():raise ValueError('Invalid source outcome')
            rr.append(dict(id=len(rr),description=description,category=category))
    if [r['description'] for r in rr]!=flat:raise ValueError('Flattening differs from upstream')
    if len({r['description'] for r in rr})!=len(rr):raise ValueError('Source duplicates require explicit audit; never silently deduplicate')
    return rr


def plan_counts(n):
    all_pairs=n*(n-1)//2;hold=min(int(.05*all_pairs),1000);target=int(2*n*np.log2(n));initial=n
    batches=max(0,int(np.ceil((target-initial)/500)));observed=min(all_pairs-hold,initial+500*batches)
    return dict(n_outcomes=n,all_pairs=all_pairs,holdout_edges=hold,target_training_edges=target,
                initial_training_edges=initial,adaptive_batches=batches,source_training_edges=observed,
                independent_samples=20*(observed+hold),nominal_target_samples=20*(target+hold),
                overshoot=observed-target)
