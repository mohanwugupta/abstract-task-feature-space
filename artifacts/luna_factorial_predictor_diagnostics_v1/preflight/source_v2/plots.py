"""Exactly three descriptive figures; no fitted calibration or new predictions."""
from pathlib import Path
import tempfile,os
import numpy as np

def figures(long,groups,matched,out,models):
    os.environ['MPLCONFIGDIR']=tempfile.mkdtemp(prefix='factorial_diag_mpl_')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors=dict(zip(models,plt.get_cmap('tab10').colors[:5]));labels={'independent':'Independent','cross':'Cross-encoder','R0_dense_L':'R0','R1_dense_L':'R1','R2_dense_L':'R2'}
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for ax,kind,title in zip(axes[:2],['single_axis','concordant'],['Single-axis (400 pairs)','Concordant (100 pairs)']):
        for model in models:
            rr=[r for r in long if r['model']==model and r['pair_class']==kind]
            ax.scatter([r['observed_favorable'] for r in rr],[r['p_favorable'] for r in rr],s=12,alpha=.38,color=colors[model],label=labels[model],rasterized=True)
        ax.plot([0,1],[0,1],color='black',lw=1,ls='--');ax.axhline(.5,c='grey',lw=.8);ax.axvline(.5,c='grey',lw=.8);ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='Observed favorable-choice rate (equal order)',ylabel='Predicted favorable-choice probability',title=title)
    for kind,label in [('single_axis','Single-axis'),('concordant','Concordant')]:
        rr=[r for r in long if r['model']=='independent' and r['pair_class']==kind];axes[2].hist([r['observed_favorable'] for r in rr],bins=np.linspace(0,1,21),alpha=.6,label=label)
    axes[2].axvline(.5,color='black',ls='--',lw=1);axes[2].set(xlabel='Observed favorable-choice rate',ylabel='Pairs',title='Empirical response distribution');axes[2].legend(fontsize=9)
    axes[0].legend(fontsize=8,loc='upper left');fig.suptitle('Frozen favorable-choice forecasts vs observed rates; descriptive exposed-bank diagnostics',fontsize=12)
    save(fig,'figure1_favorable_choice_calibration')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    for ax,kind,title in zip(axes,['single_axis','concordant'],['Single-axis','Concordant']):
        data=[[r['margin'] for r in long if r['model']==m and r['pair_class']==kind] for m in models]
        box=ax.boxplot(data,positions=np.arange(5),widths=.55,patch_artist=True,showfliers=True,flierprops=dict(markersize=2,alpha=.35))
        for patch,m in zip(box['boxes'],models):patch.set_facecolor(colors[m]);patch.set_alpha(.6)
        ax.axhspan(-.5,0,color='#d55e00',alpha=.055);ax.axhspan(0,.05,color='#e6ab02',alpha=.13);ax.axhline(0,color='black',lw=1);ax.axhline(.05,color='grey',ls=':',lw=1)
        ax.set_xticks(np.arange(5),[labels[m] for m in models],rotation=20);ax.set(ylim=(-.51,.51),ylabel='Signed margin: p(favorable) − 0.5',title=title)
    fig.suptitle('Direction and magnitude: negative = wrong sign; (0, 0.05] = descriptive weak bin',fontsize=11)
    save(fig,'figure2_signed_margin_distributions')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    domains=sorted({r['domain'] for r in long});matrix=np.array([[np.mean([r['margin'] for r in long if r['model']==m and r['domain']==d and r['directional']]) for m in models] for d in domains]);lim=max(.01,float(np.max(np.abs(matrix))))
    im=ax.imshow(matrix,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto');ax.set_xticks(range(5),[labels[m] for m in models],rotation=25);ax.set_yticks(range(10),domains);ax.set_title('Mean signed margin by locked domain\n(5 families per domain; descriptive)')
    for i in range(10):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',fontsize=8,color='black' if abs(matrix[i,j])<lim*.6 else 'white')
    fig.colorbar(im,ax=ax,label='p(favorable) − 0.5',shrink=.8)
    for j,m in enumerate(models):
        rr=[r for r in matched if r['model']==m and r['pair_class']!='tradeoff'];v=np.mean([r['probability_difference_integrated_minus_independent'] for r in rr]);families=['S'+str(i).zfill(2) for i in range(1,51)]
        # CIs already persisted for the two contrast classes. Plot them separately.
        for offset,kind,marker in [(-.12,'single_axis','o'),(.12,'concordant','s')]:
            r=next(r for r in groups if r['model']==m and r.get('dimension')=='matched_construction' and r['level']==kind);key='probability_difference_integrated_minus_independent'
            bx.errorbar(r[key],j+offset,xerr=[[r[key]-r[key+'_lo']],[r[key+'_hi']-r[key]]],fmt=marker,color=colors[m],capsize=3,label=kind if j==0 else None)
    bx.axvline(0,c='black',ls='--',lw=1);bx.set_yticks(range(5),[labels[m] for m in models]);bx.invert_yaxis();bx.set(xlabel='Matched p(favorable): integrated − independent',title='Construction differences\n95% fixed-fit family bootstrap intervals');bx.legend(fontsize=9)
    save(fig,'figure3_domain_and_construction')
