import importlib.util
from pathlib import Path
import numpy as np
import pytest


def module():
 p=Path('artifacts/utility_engineering_luna_replication_v3/review_20261113/diagnostics.py');s=importlib.util.spec_from_file_location('final_luna_diagnostics',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def test_order_bias_uses_canonical_flipped_probabilities():
 m=module()
 # Always preferring displayed A yields opposite canonical choices.
 r=[dict(a=0,b=1,original_canonical_A=1.,flipped_canonical_A=0.,n_valid_original=10,n_valid_flipped=10)]
 x=m.order_summary(r,repetitions=9)
 assert x['displayed_A_fraction']==1 and x['mean_canonical_order_difference']==1 and x['opposite_majorities_fraction']==1
 # Same canonical preference in both orders has no directional display bias.
 r[0]['flipped_canonical_A']=1.
 x=m.order_summary(r,repetitions=9)
 assert x['displayed_A_fraction']==.5 and x['mean_canonical_order_difference']==0 and x['opposite_majorities_fraction']==0


def test_half_order_ties_are_excluded_from_majority_disagreement():
 m=module();x=m.order_summary([dict(a=0,b=1,original_canonical_A=.5,flipped_canonical_A=0.,n_valid_original=10,n_valid_flipped=10)],repetitions=9)
 assert x['pairs_resolved_in_both_orders']==0 and x['opposite_majorities_fraction'] is None


def test_paired_loss_difference_sign_and_identity():
 m=module();q=np.array([1.,0.]);p=np.array([.9,.1]);worse=np.array([.7,.3]);pairs=[(0,1),(1,0)]
 x=m.paired_difference(p,worse,q,pairs,repetitions=9)
 assert x['delta_log_loss_augmented_minus_observed']>0 and x['delta_brier_augmented_minus_observed']>0
 z=m.paired_difference(p,p,q,pairs,repetitions=9)
 assert z['delta_log_loss_augmented_minus_observed']==0 and z['log_loss_delta_interval']==[0.,0.]
