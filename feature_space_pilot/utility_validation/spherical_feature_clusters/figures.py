"""Three fixed-scope appendix figures with complete, stable source tables."""
from collections import defaultdict
from pathlib import Path
import textwrap

import numpy as np

from ...io import file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read,table
from .semantic import csv_rows


def source_tables(config):
    root=Path(config['output_root']);profiles=csv_rows(root/'validity/cluster_profiles.csv')
    boots={r['cluster']:r for r in csv_rows(root/'validity/bootstrap_cluster_summary.csv')}
    f1=[dict(r,bootstrap_agreement=boots[r['cluster']]['mean_membership_agreement'],bootstrap_survival=boots[r['cluster']]['survival_fraction']) for r in profiles]
    f2=csv_rows(root/'cluster_contributions.csv');f3=csv_rows(root/'within_cluster_directional_contrasts.csv')
    table(root/'figures/F1_source.csv',f1);table(root/'figures/F2_source.csv',f2);table(root/'figures/F3_source.csv',f3)
    table(root/'figures/cluster_key.csv',[dict(cluster=r['cluster'],verbatim_D60_medoid=r['name'],medoid_feature=r['medoid_feature']) for r in profiles])
    return f1,f2,f3


def generate(config):
    import os
    os.environ.setdefault('MPLCONFIGDIR','/tmp/spar-spherical-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(config['output_root']);dest=root/'figures';dest.mkdir(parents=True,exist_ok=True)
    f1,f2,f3=source_tables(config);plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':9})
    save=lambda fig,name:[fig.savefig(dest/(name+'.'+ext),dpi=180,bbox_inches='tight') for ext in ['png','svg','pdf']]
    # F1: no dimensionality reduction or utility-dependent projection.
    fig,ax=plt.subplots(2,2,figsize=(15,10));xx=np.arange(config['primary_k'])
    assignments=read(root/'semantic/assignments.json')
    dcounts=[sum(r['cluster']==c and r['cohort']=='D60' for r in assignments) for c in xx]
    vcounts=[sum(r['cluster']==c and r['cohort']=='V120' for r in assignments) for c in xx]
    ax[0,0].bar(xx-.2,dcounts,.4,label='D60 native');ax[0,0].bar(xx+.2,vcounts,.4,label='V120 projected',color='#cc7733')
    ax[0,0].set_title('A. Cluster size: all native occurrences',loc='left',fontweight='bold');ax[0,0].set_xlabel('Cluster ID');ax[0,0].set_ylabel('Propositions');ax[0,0].legend()
    with np.load(root/'validity/similarity_distributions.npz',allow_pickle=False) as d:
        ax[0,1].hist(d['within'],bins=40,alpha=.6,density=True,label='Within-cluster exact-group pairs')
        ax[0,1].hist(d['between'],bins=40,alpha=.5,density=True,label='Between-cluster pairs',color='#cc7733')
    ax[0,1].set_title('B. Full cosine similarity distributions',loc='left',fontweight='bold');ax[0,1].set_xlabel('Cosine in original MPNet space');ax[0,1].set_ylabel('Density');ax[0,1].legend(fontsize=8)
    ax[1,0].plot(xx,[float(r['seed_membership_agreement']) for r in f1],'o-',label='20 starts, Hungarian matched')
    ax[1,0].plot(xx,[float(r['bootstrap_agreement']) for r in f1],'s-',label='40 whole-outcome resamples',color='#cc7733')
    ax[1,0].axhline(.7,color='#777777',ls='--',lw=1);ax[1,0].set_ylim(0,1.05);ax[1,0].set_title('C. Shared-member stability by cluster',loc='left',fontweight='bold');ax[1,0].set_ylabel('Mean membership agreement');ax[1,0].set_xlabel('Cluster ID');ax[1,0].legend(fontsize=8)
    for cohort,color in [('D60','#2266aa'),('V120','#cc7733')]:
        values=[r['margin'] for r in assignments if r['cohort']==cohort]
        ax[1,1].hist(values,bins=35,alpha=.5,density=True,label=cohort,color=color)
    ax[1,1].set_title('D. Assignment margins (not probabilities)',loc='left',fontweight='bold');ax[1,1].set_xlabel('Assigned cosine minus best alternative');ax[1,1].set_ylabel('Density');ax[1,1].legend()
    fig.suptitle('Figure F1 · D60-only spherical discovery, K=30',fontsize=15,fontweight='bold',y=.99)
    fig.text(.06,.015,'900 exact-text groups; all 2,827 native occurrences retained. Intrinsic metrics and stability do not establish independent semantic validity.',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.96]);save(fig,'Figure_F1_semantic_coherence_stability');plt.close(fig)
    # F2: all clusters in ID order, never sorted by utility contribution.
    fig,axes=plt.subplots(1,2,figsize=(17,17),sharey=True)
    by={(r['cohort'],r['model'],int(r['cluster'])):r for r in f2}
    for ax,cohort in zip(axes,['D60','V120']):
        for model,shift,color,label in [('B0',-.12,'#2266aa','PCA B0'),('baseline_mean',.12,'#cc7733','Feature mean')]:
            for c in range(config['primary_k']):
                r=by[cohort,model,c]
                if r['mean_allocated']=='':continue
                x=float(r['mean_allocated']);y=c+shift;eligible=r['ranking_eligible']=='True'
                ax.scatter(x,y,color=color,s=20,facecolors=color if eligible else 'none',label=label if c==0 else None,zorder=3)
                if r['low']!='':ax.plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=1)
                if model=='B0':ax.annotate(f"{r['n_outcomes']}o/{r['n_categories']}c",(1.01,c),xycoords=('axes fraction','data'),fontsize=7,va='center')
        ax.axvline(0,color='#777777',lw=.8);ax.grid(axis='x',alpha=.15);ax.set_title(cohort+(' · category-held-out fits' if cohort=='D60' else ' · one frozen D60 fit'),fontweight='bold',pad=15)
        ax.set_xlabel('Conditional mean native allocated contribution');ax.legend(loc='lower right',fontsize=8)
    axes[0].set_yticks(xx,['\n'.join(textwrap.wrap(f"C{c:02}: "+f1[c]['name'],46)) for c in range(config['primary_k'])],fontsize=8)
    axes[0].invert_yaxis();fig.suptitle('Figure F2 · Cluster contributions and uncertainty in both frozen models',fontsize=15,fontweight='bold',y=.99)
    fig.text(.03,.015,'All 30 clusters in fixed ID order. o/c = encoded outcomes / source categories. 95% category-block intervals; missing below three categories.\nOpen markers: low coverage; ranking suppressed. Conditional means depend on reference, weights and occurrence. Contributions are not causal effects.',fontsize=9)
    fig.subplots_adjust(left=.31,right=.94,bottom=.06,top=.95,wspace=.25);save(fig,'Figure_F2_frozen_cluster_contributions');plt.close(fig)
    # F3: separate directional coordinates from ambiguous/compatible examples.
    directional=[r for r in f3 if r['model']=='B0' and r['audited_directional_contrast']=='True'];other=[r for r in f3 if r['model']=='B0' and r['audited_directional_contrast']!='True']
    ff={(r['pair_id'],r['model']):r for r in f3}
    fig=plt.figure(figsize=(18,16));grid=fig.add_gridspec(2,2,height_ratios=[1,2.1],width_ratios=[1,1])
    a=fig.add_subplot(grid[0,0]);b=fig.add_subplot(grid[0,1]);cax=fig.add_subplot(grid[1,:])
    labels=[]
    for i,r in enumerate(directional):
        high=r['left_text'] if r['semantic_higher_side']=='left' else r['right_text'];low=r['right_text'] if r['semantic_higher_side']=='left' else r['left_text']
        labels.append('\n'.join(textwrap.wrap(high+' / '+low,45)))
        for model,shift,color in [('B0',-.12,'#2266aa'),('baseline_mean',.12,'#cc7733')]:
            x=float(ff[r['pair_id'],model]['semantic_high_minus_low']);a.scatter(x,i+shift,color=color,label=model if i==0 else None)
    a.set_yticks(np.arange(len(labels)),labels,fontsize=8);a.invert_yaxis();a.axvline(0,color='#777777',lw=.8);a.set_xlabel('Semantic-axis high − low, same frozen readout');a.legend(fontsize=8)
    a.set_title('A. Four same-analyst direction contrasts',fontweight='bold',loc='left',pad=15)
    cross=csv_rows(root/'cross_topic_consistency.csv');families=sorted({r['semantic_axis'] for r in cross});bycross={r['semantic_axis']:r for r in cross if r['model']=='B0'}
    for i,family in enumerate(families):
        r=bycross[family];b.barh(i-.15,int(r['n_source_categories_touched']),height=.3,color='#b6cbdc',label='Categories touched' if i==0 else None)
        b.barh(i+.15,int(r['n_within_contrast_categories']),height=.3,color='#2266aa',label='Categories with within-topic contrasts' if i==0 else None)
    b.axvline(3,color='#777777',ls='--',lw=1);b.set_yticks(range(len(families)),families);b.set_xlim(0,3.5);b.set_xlabel('Source-category coverage; required ≥3 within-category');b.set_title('B. Cross-topic evidence remains sparse',fontweight='bold',loc='left',pad=15);b.legend(fontsize=8,loc='upper right')
    labels=[]
    for i,r in enumerate(other):
        labels.append('\n'.join(textwrap.wrap(r['left_text']+' / '+r['right_text'],75)))
        for model,shift,color in [('B0',-.12,'#2266aa'),('baseline_mean',.12,'#cc7733')]:cax.scatter(float(ff[r['pair_id'],model]['left_minus_right']),i+shift,color=color,s=24)
    cax.set_yticks(np.arange(len(labels)),labels,fontsize=8);cax.invert_yaxis();cax.axvline(0,color='#777777',lw=.8);cax.grid(axis='x',alpha=.15)
    cax.set_title('C. Quantity, timing, compatible and unresolved contrasts — no equivalence or value-order claim',fontweight='bold',loc='left',pad=20)
    cax.set_xlabel('Left − right unpooled sentence score; not desirability order')
    fig.suptitle('Figure F3 · Opposing predicates, scope changes and negative controls',fontsize=15,fontweight='bold',y=.995)
    fig.text(.03,.01,'Same-analyst text review, not independent validation. Three biodiversity pairs share one sentence; contexts, scope and modalities differ.\nA positive semantic-axis difference does not establish that more of the target is preferable. No general evaluative relation is confirmed.',fontsize=9)
    fig.subplots_adjust(left=.36,right=.97,bottom=.06,top=.94,hspace=.35,wspace=1.2);save(fig,'Figure_F3_within_cluster_relationships');plt.close(fig)
    paths=[dest/f'{name}_source.csv' for name in ['F1','F2','F3']]
    receipt=dict(files={str(p):file_hash(p) for p in paths},selection='All 30 clusters; all 15 text-reviewed pairs. Fixed before contributions, no sign/utility filtering.')
    existing=root/'report/figure_source_receipt.json'
    freeze(existing,receipt)
    return dict(figures=[str(dest/(name+'.png')) for name in ['Figure_F1_semantic_coherence_stability','Figure_F2_frozen_cluster_contributions','Figure_F3_within_cluster_relationships']])
