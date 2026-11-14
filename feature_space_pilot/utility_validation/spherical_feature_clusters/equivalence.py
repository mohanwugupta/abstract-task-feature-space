"""Only normalized-identical text is automatically equivalent. No chains."""
from collections import defaultdict
import re
import unicodedata

from ...io import digest


def text_key(text):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',text)).strip()


def exact_groups(rows):
    grouped=defaultdict(list);mapping={}
    for r in rows:grouped[text_key(r['proposition'])].append(r)
    result=[]
    for text,rr in sorted(grouped.items()):
        gid='eq_'+digest(text)[:20]
        result.append(dict(group_id=gid,normalized_text=text,feature_ids=[r['feature_id'] for r in rr],
                           n_native_occurrences=len(rr),verification='normalized_identical_text_only'))
        for r in rr:
            if r['feature_id'] in mapping:raise ValueError('Repeated occurrence ID')
            mapping[r['feature_id']]=gid
    return result,mapping
