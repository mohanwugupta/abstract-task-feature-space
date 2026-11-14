"""A self-contained HTML atlas; no servers, CDN assets, fetches or model calls."""
import json
from pathlib import Path

from ..feature_interpretation.audit import read
from .semantic import csv_rows


def atlas_data(config):
    root=Path(config['output_root']);assignments=read(root/'semantic/assignments.json')
    profiles={int(r['cluster']):r for r in csv_rows(root/'validity/cluster_profiles.csv')}
    stability={int(r['cluster']):r for r in csv_rows(root/'validity/bootstrap_cluster_summary.csv')}
    reviews=read(root/'review/same_analyst_decisions.json');notes={r['cluster']:r for r in reviews['cluster_reviews']}
    reps=csv_rows(root/'validity/cluster_representatives.csv');contrast=csv_rows(root/'within_cluster_directional_contrasts.csv')
    summaries=csv_rows(root/'cluster_contributions.csv')
    values={}
    for r in csv_rows(root/'results/native_sentence_contributions.csv'):
        values.setdefault(r['feature_id'],{})[r['model']]={k:float(r[k]) for k in ['contribution','direction_score','aggregation_weight']}
    clusters=[]
    for c in range(config['primary_k']):
        rr=[r for r in assignments if r['cluster']==c]
        clusters.append(dict(cluster=c,name=profiles[c]['name'],profile=profiles[c],bootstrap=stability[c],inspection=notes[c],
            n_v120=sum(r['cohort']=='V120' for r in rr),independent_validity='unresolved',
            interpretation='Mixed/uncertain' if notes[c]['core_coherence']=='mixed' else 'Topical core; evaluative transfer unresolved',
            representatives=[r for r in reps if int(r['cluster'])==c],
            contrasts=[r for r in contrast if int(r['cluster'])==c],
            contribution_summaries=[r for r in summaries if int(r['cluster'])==c],
            members=[dict(r,readouts=values[r['feature_id']]) for r in rr]))
    return dict(run_id=config['run_id'],n_native=2827,primary_k=30,clusters=clusters,
        semantic_seal=read(root/'semantic_cluster_seal.json')['sealed_at'],
        independent_review='Unavailable; same-analyst text inspection, not human validation.',
        cost_usd=0,models='Frozen B0 / full-dimensional feature-mean Ridge',
        warning='Post-exposure exploratory interpretation. No cluster identifies GPT-4o internal features or causal preferences. More of a semantic variable is not automatically desirable.')


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Semantic cluster atlas — SPAR</title>
<style>
:root{font-family:system-ui,sans-serif;color:#1d2939;background:#f5f7fa;font-size:15px}*{box-sizing:border-box}body{margin:0}header{padding:28px 32px;background:#17374e;color:white}h1{font-size:28px;margin:0 0 8px}header p{max-width:1000px;line-height:1.55;margin:6px 0}.tag{display:inline-block;border-radius:5px;padding:4px 8px;background:#e7eef5;color:#17374e;font-size:12px;margin:4px 6px 4px 0}.notice{background:#fff4d9;border:1px solid #dec88a;padding:12px 18px;line-height:1.5;margin:18px 0}.tools{padding:18px 32px;background:white;border-bottom:1px solid #dae1e8;display:flex;flex-wrap:wrap;gap:14px;align-items:center}input[type=search]{padding:10px;min-width:260px;flex:1}select{padding:10px}label{display:flex;gap:6px;align-items:center}main{display:grid;grid-template-columns:320px 1fr;gap:24px;padding:24px 32px}nav{max-height:83vh;overflow:auto}button.cluster{display:block;text-align:left;border:1px solid #d8e0e9;border-radius:7px;background:white;padding:13px;width:100%;margin-bottom:8px;cursor:pointer;line-height:1.4}button.cluster.active{border:2px solid #21668d;background:#edf6fc}.counts{display:block;font-size:12px;color:#526274;margin-top:4px}article{background:white;padding:24px;border-radius:9px;min-width:0}h2{font-size:23px;line-height:1.4;margin-top:0}h3{font-size:18px;margin-top:28px}.stats{display:flex;gap:12px;flex-wrap:wrap}.stat{background:#eef3f7;padding:12px;border-radius:5px;min-width:120px}.stat strong{display:block;font-size:22px}.muted{color:#5b6877;line-height:1.5}.row{padding:14px 0;border-top:1px solid #e2e7ed}.sentence{font-weight:600;line-height:1.5}.context{font-size:13px;color:#4d5d6f;line-height:1.5;margin-top:5px}.ids{font:11px ui-monospace,monospace;overflow-wrap:anywhere;color:#697789}.pair{padding:12px;background:#f6f8fa;margin:10px 0;line-height:1.6}.score{font:13px ui-monospace,monospace;background:#eef2f7;padding:7px;margin-top:6px;line-height:1.5}details{margin:12px 0}summary{cursor:pointer}a{color:#17618c}footer{padding:20px 32px;color:#647286}@media(max-width:850px){main{grid-template-columns:1fr;padding:18px}nav{max-height:280px}header,.tools{padding:20px}article{padding:18px}}
</style><header><h1>Semantic cluster atlas</h1><p>2,827 original propositions · D60 discovery, frozen-centroid V120 assignment · true spherical k-means, K=30</p><p id="warning"></p><span class="tag">All original occurrences preserved</span><span class="tag">Independent validity unresolved</span><span class="tag">Offline · $0 new API spend</span></header>
<section class="tools"><input id="search" type="search" aria-label="Search propositions, outcomes or categories" placeholder="Search original propositions, outcomes or categories"><label>Cohort <select id="cohort"><option value="all">D60 + V120</option><option>D60</option><option>V120</option></select></label><label><input id="readout" type="checkbox">Show frozen readouts</label><span id="matches" aria-live="polite"></span></section>
<main><nav id="clusters" aria-label="Clusters"></nav><article id="detail"></article></main><footer>Medoid names are verbatim D60 sentences. Cosines and margins are diagnostics, not calibrated probabilities. Exported CSV/JSON tables retain all provenance and contributions. A result-masked review packet is separate from this atlas.</footer>
<script id="atlas-data" type="application/json">__DATA__</script><script>
const DATA=JSON.parse(document.getElementById('atlas-data').textContent);let selected=0;
const byId=id=>document.getElementById(id);const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n};
function matches(r){const q=byId('search').value.trim().toLowerCase(),c=byId('cohort').value;return(c==='all'||r.cohort===c)&&(!q||[r.proposition,r.outcome_text,r.source_category,r.feature_id,r.job_id].join(' ').toLowerCase().includes(q))}
function filtered(c){return c.members.filter(matches)}
function stat(label,value){const n=el('div',undefined,'stat');n.append(el('strong',value),el('span',label));return n}
function nfmt(x){return Number.isFinite(Number(x))?Number(x).toFixed(3):'unresolved'}
function render(){let count=0;const nav=byId('clusters');nav.replaceChildren();DATA.clusters.forEach(c=>{const members=filtered(c);count+=members.length;if(!members.length)return;const b=el('button',`C${String(c.cluster).padStart(2,'0')} · ${c.name}`,'cluster'+(selected===c.cluster?' active':''));b.append(el('span',`${members.length} matches · D60 ${c.profile.n_occurrences} · V120 ${c.n_v120}`,'counts'));b.onclick=()=>{selected=c.cluster;render()};nav.append(b)});byId('matches').textContent=`${count} native occurrences`;const c=DATA.clusters.find(c=>c.cluster===selected);if(!filtered(c).length){const first=DATA.clusters.find(c=>filtered(c).length);if(first){selected=first.cluster;return render()}}
 const panel=byId('detail');panel.replaceChildren();if(!count){panel.append(el('h2','No matching propositions'));return}panel.append(el('h2',`C${String(c.cluster).padStart(2,'0')} · ${c.name}`));const stats=el('div',undefined,'stats');stats.append(stat('D60 exact groups',c.profile.n_groups),stat('D60 outcomes',c.profile.n_d60_outcomes),stat('D60 categories',c.profile.n_d60_categories),stat('seed agreement',nfmt(c.profile.seed_membership_agreement)),stat('bootstrap agreement',nfmt(c.bootstrap.mean_membership_agreement)));panel.append(stats);
 panel.append(el('p',c.inspection.note,'muted'));panel.append(el('div',`${c.interpretation}. Same-analyst inspection only; independent semantic validity unresolved.`,'notice'));
 if(byId('readout').checked){panel.append(el('p','Native contributions use original 1/n weights and the fitted reference. D60 uses held-out fits; V120 shares one D60 fit. Do not compare arbitrary D60 fit scores as one direction. Zero encoded contribution is not property absence.','notice'));c.contribution_summaries.forEach(r=>panel.append(el('div',`${r.cohort} · ${r.model}: conditional allocated mean ${nfmt(r.mean_allocated)} [${r.low===''?'unresolved':nfmt(r.low)}, ${r.high===''?'unresolved':nfmt(r.high)}] · ${r.n_outcomes} outcomes / ${r.n_categories} categories · ${r.ranking_status}`,'score')))};
 const examples=el('details');examples.append(el('summary','Representative, random and low-affinity original sentences'));c.representatives.forEach(r=>examples.append(el('div',`${r.selection}: ${r.proposition} (cosine ${nfmt(r.cosine)})`,'context')));panel.append(examples);
 if(c.contrasts.length){panel.append(el('h3','Oppositions and contrary complete-property examples'));const pairs=new Map();c.contrasts.forEach(r=>{if(!pairs.has(r.pair_id))pairs.set(r.pair_id,[]);pairs.get(r.pair_id).push(r)});pairs.forEach(rr=>{const r=rr[0],box=el('div',undefined,'pair');box.append(el('div',`“${r.left_text}”`),el('div',`“${r.right_text}”`),el('div',`${r.complete_property_judgment}: ${r.comparison_note}`,'context'));if(byId('readout').checked)rr.forEach(x=>box.append(el('div',`${x.model}: left − right ${nfmt(x.left_minus_right)}; semantic-axis high − low ${x.semantic_high_minus_low===''?'unresolved':nfmt(x.semantic_high_minus_low)}`,'score')));panel.append(box)})}
 panel.append(el('h3',`Original native propositions (${filtered(c).length} shown)`));filtered(c).forEach(r=>{const box=el('section',undefined,'row');box.append(el('div',r.proposition,'sentence'),el('div',`${r.cohort} · ${r.source_category} · cosine ${nfmt(r.cosine)} · margin ${nfmt(r.margin)}`,'context'),el('div',r.outcome_text,'context'),el('div',`${r.feature_id} · ${r.outcome_id} · generation ${r.generation_id} · ${r.equivalence_group}`,'ids'));if(byId('readout').checked)Object.entries(r.readouts).forEach(([model,v])=>box.append(el('div',`${model}: native contribution ${nfmt(v.contribution)} · sentence score ${nfmt(v.direction_score)} · pooling weight ${v.aggregation_weight.toFixed(6)}`,'score')));panel.append(box)})}
byId('warning').textContent=DATA.warning;['search','cohort','readout'].forEach(id=>byId(id).addEventListener(id==='search'?'input':'change',render));render();
</script></html>'''


def write(config):
    root=Path(config['output_root']);data=atlas_data(config)
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (root/'cluster_atlas.json').write_text(json.dumps(data,ensure_ascii=False,sort_keys=True)+'\n')
    (root/'cluster_atlas.html').write_text(HTML.replace('__DATA__',payload))
    return dict(atlas=str(root/'cluster_atlas.html'),n_members=sum(len(c['members']) for c in data['clusters']))
