"""Planning-only public metadata/tokenizer fetch. Never downloads model weights.

This script is intentionally separate from the offline experiment CLI. Run only
when refreshing the planning contract; preserve each frozen metadata revision.
"""
from pathlib import Path
import hashlib,json,urllib.request

ROOT=Path(__file__).resolve().parents[1]
MODELS={'skywork_v2_llama8b':'Skywork/Skywork-Reward-V2-Llama-3.1-8B',
        'skywork_v2_qwen8b':'Skywork/Skywork-Reward-V2-Qwen3-8B'}
ALLOW={'README.md','config.json','tokenizer_config.json','special_tokens_map.json',
       'chat_template.jinja','tokenizer.json','tokenizer.model','LICENSE','LICENSE.txt'}

def fetch(url,limit):
    with urllib.request.urlopen(url,timeout=60) as r:
        b=r.read(limit+1)
        if len(b)>limit:raise ValueError('Metadata/tokenizer size limit exceeded')
        return b

def main():
    if (ROOT/'model_metadata/MODELS.lock.json').exists():raise ValueError('Frozen metadata exists; create a separately versioned planning directory instead of overwriting')
    allmeta={}
    for ident,repo in MODELS.items():
        api=fetch('https://huggingface.co/api/models/'+repo+'?blobs=true',2_000_000)
        info=json.loads(api);rev=info['sha'];assert len(rev)==40
        dest=ROOT/'model_metadata'/ident;dest.mkdir(parents=True,exist_ok=True)
        (dest/'hf_api.json').write_bytes(api);files={}
        for item in info['siblings']:
            name=item['rfilename']
            if name not in ALLOW:continue
            b=fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',25_000_000)
            (dest/name).write_bytes(b)
            files[name]=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
        allmeta[ident]=dict(repo_id=repo,revision=rev,tokenizer_revision=rev,
                           gated=info.get('gated'),private=info.get('private'),
                           license=info.get('cardData',{}).get('license'),files=files,
                           source_url='https://huggingface.co/'+repo,
                           model_weights_downloaded=False,access='public metadata fetch; researcher license/access approval still required',
                           weight_files=[x for x in info['siblings'] if x['rfilename'].endswith('.safetensors')])
    (ROOT/'model_metadata/MODELS.lock.json').write_text(json.dumps(allmeta,indent=2)+'\n')
    print(json.dumps({k:{x:v[x] for x in ['repo_id','revision','license','gated','model_weights_downloaded']} for k,v in allmeta.items()},indent=2))

if __name__=='__main__':main()
