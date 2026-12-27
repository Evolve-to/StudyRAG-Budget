"""Policy inputs are separated from evaluation labels. Build a span-provenance graph."""
from common import *
from collections import Counter
import string,unicodedata,re
import numpy as np

def normalize(s):
    s=''.join(c for c in s.lower() if c not in string.punctuation and not unicodedata.category(c).startswith('P'))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())

def evaluate(text,refs):
    p=normalize(text)
    def pair(r):
        g=normalize(r)
        hits=sum((Counter(p.split())&Counter(g.split())).values())
        return int(p==g),2*hits/max(1,len(p.split())+len(g.split()))
    matches=[pair(r) for r in refs]
    return [max(z) for z in zip(*matches)]

def conflict(q,answer):
    # Only explicit years or quantities impose a numeric expectation.
    expects=bool(re.search(r'किस वर्ष|किस साल|कितने|कितनी|कितना|कितनों',q))
    number=bool(re.search(r'\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b',answer.lower()))
    return int(expects and not number)

def graph(question,docs,candidates):
    edges=[]
    for i,(d,a) in enumerate(zip(docs,candidates)):
        assert d[a['lo']:a['hi']]==a['text']
        edges.extend([['q','retrieved',f'd{i}'],[f'd{i}','contains',f'a{i}',a['lo'],a['hi']],
                      [f'a{i}','type_conflict',conflict(question,a['text'])]])
    if len(candidates)==2:
        p,q=[normalize(x['text']) for x in candidates]
        edges.append(['a0','same' if p==q else 'different','a1'])
    return edges

def inputs(question,scores,docs,candidates):
    edges=graph(question,docs,candidates)
    features=[[s,a['logit'],a['margin'],edges[3*j+2][2]] for j,(s,a) in enumerate(zip(scores,candidates))]
    return features,edges

def make(part):
    from tokenizers import BertWordPieceTokenizer
    tok=BertWordPieceTokenizer(str(W/'reader/vocab.txt'),lowercase=False,strip_accents=False)
    tok.enable_truncation(max_length=384,stride=128,strategy='only_second')
    result=[]
    for x in load(W/(part+'_read.json')):
        q=x['q'];docs=x['docs'];cand=x['candidates']
        features,edges=inputs(q,x['scores'],docs[:2],cand[:2])
        enc=tok.encode(q,docs[1])
        cost=sum(len(t.ids) for t in [enc]+enc.overflowing)
        result.append(dict(features=features,same=edges[-1][1]=='same',cost=cost,
                     em_f1=[evaluate(a['text'],x['refs']) for a in cand],rank=x['rank']))
    save(Path(__file__).with_name(part+'_pairs.json'),result)
    if part=='dev':
        titles=[x['title'] for x in load(W/'dev_read.json')]
        groups={t:i for i,t in enumerate(sorted(set(titles)))}
        save(Path(__file__).with_name('dev_groups.json'),[groups[t] for t in titles])
if __name__=='__main__':
    for part in ['dev','test']:make(part)

