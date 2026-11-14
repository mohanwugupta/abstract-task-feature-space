// Exercise the actual standalone atlas script without external browser packages.
// This is a DOM/control smoke check, not a claim of visual browser validation.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const path=process.argv[2]??'artifacts/utility_spherical_feature_clusters_v1/cluster_atlas.html';
const html=fs.readFileSync(path,'utf8');
const scripts=[...html.matchAll(/<script(?: [^>]*)?>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
assert.equal(scripts.length,2);
const data=JSON.parse(scripts[0]);
class Element {
  constructor(tag='div'){this.tagName=tag;this.children=[];this.textContent='';this.value='';this.checked=false;this.listeners={};}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=[...nodes];this.textContent='';}
  addEventListener(name,fn){this.listeners[name]=fn;}
  emit(name){this.listeners[name]();}
}
const ids=new Map(['atlas-data','search','cohort','readout','warning','matches','clusters','detail'].map(id=>[id,new Element()]));
ids.get('atlas-data').textContent=scripts[0];ids.get('cohort').value='all';
const context=vm.createContext({document:{getElementById:id=>ids.get(id),createElement:tag=>new Element(tag)}});
vm.runInContext(scripts[1],context);
assert.match(ids.get('matches').textContent,/2827/);assert.equal(ids.get('clusters').children.length,30);
ids.get('cohort').value='D60';ids.get('cohort').emit('change');assert.match(ids.get('matches').textContent,/944/);
ids.get('cohort').value='V120';ids.get('cohort').emit('change');assert.match(ids.get('matches').textContent,/1883/);
ids.get('search').value='zzzz_no_feature_can_match_zzzz';ids.get('search').emit('input');assert.equal(ids.get('matches').textContent,'0 native occurrences');
ids.get('cohort').value='all';ids.get('search').value=data.clusters[3].members[0].feature_id;ids.get('search').emit('input');assert.equal(ids.get('matches').textContent,'1 native occurrences');
ids.get('readout').checked=true;ids.get('readout').emit('change');
const text=n=>typeof n==='string'?n:[n.textContent,...n.children.map(text)].join(' ');
assert.match(text(ids.get('detail')),/native contribution/);assert.match(text(ids.get('detail')),/conditional allocated mean/);
ids.get('search').value='';ids.get('search').emit('input');ids.get('clusters').children.at(-1).onclick();assert.equal(vm.runInContext('selected',context),29);
assert.match(text(ids.get('detail')),/C29/);
console.log(JSON.stringify({native_occurrences:2827,clusters:30,checks:['initial render','D60 filter','V120 filter','empty search','exact occurrence search','readout toggle','conditional summaries','cluster navigation'],status:'passed',scope:'Actual application script under a minimal DOM, not full-browser visual QA.'},null,2));
