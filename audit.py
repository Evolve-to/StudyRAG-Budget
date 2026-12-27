"""Reconstruct anonymized paired observations from StudyRAG v2_main."""
from common import *
from norm import normalize
from collections import Counter,defaultdict
import numpy as np

def score(a,refs):
    p=normalize(a or '').split()
    def match(t):
        t=normalize(t).split()
        return int(bool(p) and p==t), 2*sum((Counter(p)&Counter(t)).values())/max(1,len(p)+len(t))
    return max(map(match,refs))

def archive():
    refs={x['qid']:x for x in rows('refs_mlqa_test.jsonl')}
    title={p['id']:p['title'] for p in rows('corpus_mlqa_en.jsonl')}
    inp={p['qid']:p['question'] for p in rows('inputs_mlqa_test.jsonl')}
    logs=defaultdict(dict)
    for fn in ['predictions_E1_mlqa.jsonl','predictions_E5_policy.jsonl']:
        for x in rows(fn):
            assert x['method'] not in logs[x['qid']]
            logs[x['qid']][x['method']]=x
    out=[]; cases=[]; groups={}
    for q in sorted(refs):
        m=logs[q]; c=m['C0']; a=m['policy_all']; f=m['F']
        assert c['draft']==a['draft']==f['draft']
        gold=refs[q]['gold_ids']['en']
        t=title[gold[0]]
        r=dict(group=groups.setdefault(t,len(groups)),gap=c['scores'][0]-c['scores'][1],
            conf=c['confidence'],risk=int(f['triggered']),seen=int(bool(set(gold)&set(c['visible']))))
        for k in ['Bx','C0','O','G','F','policy_all','policy_random','policy_risk']:
            x=m[k]
            r[k],r[k+'F1']=score(x['candidate'],refs[q]['answers']['en'])
            r[k+'cost']=x['in_tokens']+x['out_tokens']
            r[k+'top']=int(any(p in gold for p in x['retrieved'][:1]))
            if k in ['F','G','policy_all']:
                r[k+'raw'],r[k+'rawF1']=score(x['new_answer'] if x['triggered'] else c['draft'],refs[q]['answers']['en'])
        out.append(r)
        cases.append(dict(title=t,question=inp[q],draft=c['draft'],retry=a['new_answer'],selected=a['candidate'],refs=refs[q]['answers']['en'],**r))
    save(W/'cases.json',cases)
    save(Path(__file__).with_name('observations.json'),out)

def external():
    data=np.load(W/'rank.npz')
    rank,score=data['rank'],data['score']
    pos=(rank==np.arange(len(rank))[:,None]).argmax(1)+1
    pool=load(W/'pool.json')
    assert len(set(x['title'] for x in pool))==len(pool)
    save(Path(__file__).with_name('holdout.json'),[dict(id=x['id'],gap=float(v[0]-v[1]),top=float(v[0]),rank=int(p)) for x,v,p in zip(pool,score,pos)])
if __name__=='__main__':
    archive()
    external()

