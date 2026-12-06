from .core import *
import tempfile
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"icml_audit_matplotlib"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(out):
    c=rows(out/'learning_curves/CURVES.csv');colors=dict(R0='#1764ab',R1='#bd3e22',R2='#3b8c47',length='#9174ad',numeric_tfidf='#8a6b20');fig,axes=plt.subplots(2,2,figsize=(11,8));metrics=[('sourceCV_log_loss','Source category OOF log loss'),('direction_majority_accuracy','Resolved-pair majority direction'),('response_and_edge_seed_SD','Two-refit loss SD'),('confidence','Mean physical-order confidence')]
    for ax,(key,label) in zip(axes.flat,metrics):
        for rep in colors:
            rr=sorted([r for r in c if r['edge_budget']=='all_available' and r['representation']==rep],key=lambda r:int(r['K_per_orientation']));x=np.array([int(r['K_per_orientation']) for r in rr]);y=np.array([float(r[key]) for r in rr]);ax.plot(x,y,'o-',label=rep,color=colors[rep],linewidth=1.5,markersize=4)
            if key=='sourceCV_log_loss':ax.fill_between(x,[float(r['loss_lo']) for r in rr],[float(r['loss_hi']) for r in rr],color=colors[rep],alpha=.09)
        if key=='sourceCV_log_loss':ax.axhline(np.log(2),color='grey',linestyle=':',label='Chance')
        ax.set(xlabel='Independent responses per physical order (K)',ylabel=label,xticks=[1,2,3,5,10]);ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=8,ncol=3);fig.suptitle('Source-only sampling audit • full historical training graph\nCategory intervals condition on fitted replicas; two seeds do not estimate full training variance',fontsize=11);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/'FIGURE_1_SAMPLE_EFFICIENCY.png',dpi=180);fig.savefig(out/'FIGURE_1_SAMPLE_EFFICIENCY.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for rep in ['R0','R1','R2']:
        rr=[next(r for r in c if r['edge_budget']==b and r['K_per_orientation']=='3' and r['representation']==rep) for b in ['1000','3000','all_available']];ax.errorbar([1,2,3],[float(r['sourceCV_log_loss']) for r in rr],yerr=[[float(r['sourceCV_log_loss'])-float(r['loss_lo']) for r in rr],[float(r['loss_hi'])-float(r['sourceCV_log_loss']) for r in rr]],fmt='o-',label=rep,color=colors[rep],capsize=3)
    ax.axhline(np.log(2),color='grey',linestyle=':',label='Chance');ax.set(xticks=[1,2,3],xticklabels=['1,000','3,000','All available'],xlabel='Training-edge budget per category fold (K=3/order)',ylabel='Source category OOF log loss',title='Reducing edges loses more than reducing repetitions');ax.legend();ax.grid(alpha=.18);fig.tight_layout();fig.savefig(out/'FIGURE_2_EDGE_BUDGET.png',dpi=180);plt.close(fig)
    rr=rows(out/'LUNA_REPLAY_METRICS.csv');fig,ax=plt.subplots(figsize=(9,4));labels=[('known','all'),('category','all'),('category','both_unseen'),('category','one_unseen'),('factorial','all'),('factorial','tradeoff')];x=np.arange(len(labels));width=.24
    for j,rep in enumerate(['R0','R1','R2']):ax.bar(x+(j-1)*width,[float(next(r for r in rr if r['model']==rep+'_dense_L' and (r['population'],r['subset'])==key)['log_loss']) for key in labels],width,label=rep,color=colors[rep])
    ax.axhline(np.log(2),color='grey',linestyle=':',label='Chance');ax.set(xticks=x,xticklabels=['Known\n1,000','Category\n1,000','Both unseen\n203','One unseen\n797','Factorial\n600','Tradeoffs\n100'],ylabel='Valid-judgment weighted conditional log loss',title='Independent frozen Luna replay');ax.legend(ncol=4);fig.tight_layout();fig.savefig(out/'FIGURE_3_LUNA_REPLAY.png',dpi=180);plt.close(fig)
