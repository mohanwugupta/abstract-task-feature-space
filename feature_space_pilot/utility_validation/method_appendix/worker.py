"""Local pinned encoder worker; run in the existing isolated inference environment."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(); p.add_argument('operation',choices=['encode','lengths','segment']); p.add_argument('input'); p.add_argument('output'); p.add_argument('--model',default='mpnet'); a=p.parse_args()
    from sentence_transformers import SentenceTransformer
    import torch
    from ..embedding_pca.embeddings import model_files, array_once
    from ..storage import freeze
    from .core import read
    sc=read('configs/utility_feature_embedding_pca.json'); spec=sc['models'][a.model]
    folder,hashes=model_files(sc,a.model,allow_download=False)
    torch.set_num_threads(4); torch.manual_seed(sc['seed']); torch.use_deterministic_algorithms(True)
    model=SentenceTransformer(str(folder.resolve()),device='cpu',local_files_only=True,trust_remote_code=False,token=False)
    model.eval(); model.default_prompt_name=None; rows=read(a.input)
    if a.operation=='encode':
        texts=[r['text'] for r in rows]
        vectors=model.encode(texts,batch_size=16,show_progress_bar=False,convert_to_numpy=True,normalize_embeddings=True,prompt='').astype(np.float32)
        array_once(Path(a.output),vectors)
        freeze(Path(a.output).with_suffix('.manifest.json'),dict(model=spec,model_file_hashes=hashes,input_ids=[r['id'] for r in rows],max_seq_length=model.max_seq_length,token_lengths=[len(t) for t in model.tokenizer(texts,add_special_tokens=True,truncation=False)['input_ids']],local_only=True))
    elif a.operation=='lengths':
        result={r['id']:len(model.tokenizer.encode(r['text'],add_special_tokens=False)) for r in rows}
        freeze(Path(a.output),result)
    else:
        result=[]
        for r in rows:
            tokens=model.tokenizer.encode(r['text'],add_special_tokens=False)
            target=r['target_tokens']; n=r['n_segments']
            if len(tokens)<target or target<n:
                raise ValueError('Prose too short for exact frozen matching; no utility access')
            # Use the earliest contiguous full-word window with exactly T tokens.
            # Wordpiece boundaries must round-trip; otherwise exact matching is
            # unavailable and the essential control stops the stage.
            wordpieces=model.tokenizer.convert_ids_to_tokens(tokens)
            boundaries={i for i,t in enumerate(wordpieces) if not t.startswith('##')}|{len(tokens)}
            segments=None
            for start in sorted(boundaries):
                end=start+target
                if end not in boundaries: continue
                cuts=[start]
                for k in range(1,n):
                    candidates=[j for j in boundaries if cuts[-1]<j<end and end-j>=n-k]
                    if not candidates: break
                    cuts.append(min(candidates,key=lambda j:(abs(j-(start+target*k/n)),j)))
                if len(cuts)!=n: continue
                cuts.append(end)
                trial=[model.tokenizer.decode(tokens[a:b],skip_special_tokens=True,clean_up_tokenization_spaces=False) for a,b in zip(cuts,cuts[1:])]
                actual=sum(len(model.tokenizer.encode(s,add_special_tokens=False)) for s in trial)
                if actual==target:
                    segments=trial; break
            if segments is None: raise ValueError('Cannot produce exact contiguous prose-token match')
            result.append(dict(id=r['id'],segments=segments,target_tokens=target,realized_tokens=target,n_segments=n,untrimmed_tokens=len(tokens),token_match_error=0,window_start=start))
        freeze(Path(a.output),result)


if __name__=='__main__': main()
