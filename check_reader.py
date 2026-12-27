"""Verify precomputed costs and the separation between splits."""
from common import *
from transformers import BertTokenizerFast
from evidence import normalize
import numpy as np

def token_cost(t,q,d):
    batch=t(q,d,truncation='only_second',max_length=384,stride=128,return_overflowing_tokens=True)
    return sum(len(z) for z in batch['input_ids'])

if __name__=='__main__':
    t=BertTokenizerFast.from_pretrained(str(W/'reader'),do_lower_case=False)
    split=[]
    for part in ['dev','test','expanded']:
        d=load(W/(part+'_read.json'))
        split.append(set(x['title'] for x in d))
        rows=load(Path(__file__).with_name(part+'_pairs.json'))
        costs=np.array([token_cost(t,x['q'],x['docs'][1]) for x in d])
        old=np.array([x['cost'] for x in rows])
        print(part,'requests',len(d),'cost differences',sum(costs!=old),'sum',sum(costs),'empty refs',
              sum(any(not normalize(s) for s in x['refs']) for x in d),'multi-window second',sum(costs>384))
        assert np.array_equal(costs,old)
    assert not split[0]&split[1] and split[1]==split[2]

