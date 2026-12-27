"""Use the same frozen reader on a harder pool. Reuse identical question/context pairs."""
from contexts import source
from reader import Reader
from fresh import Encoder
from common import *
import numpy as np,time

if __name__=='__main__':
    pool=load(W/'pool.json')
    titles={x['title'] for x in pool}
    docs=[x['passage'] for x in pool]
    extra=sorted({x[2] for x in source('test') if x[1] in titles}-set(docs))
    enc=Encoder()
    vectors=np.vstack([np.load(W/'docs.npy'),enc.encode(['passage: '+d for d in extra])])
    docs.extend(extra)
    sim=enc.encode(['query: '+x['question'] for x in pool])@vectors.T
    idx=np.argsort(-sim,axis=1)
    data=load(W/'test_inputs.json')
    pending=set()
    for i,x in enumerate(data):
        for j in idx[i,:2]:
            if docs[j] not in x['docs']:pending.add((x['q'],docs[j]))
    pending=sorted(pending,key=lambda p:(len(p[1]),p))
    print('new contexts',len(pending),flush=True)
    ans={}
    reader=Reader()
    for i in range(0,len(pending),8):
        chunk=pending[i:i+8]
        ans.update(zip(chunk,reader.read(chunk)))
        if i%200==0:print(i,flush=True)
    save(W/'extra_answers.json',[[q,d,v] for (q,d),v in ans.items()])
    if not (W/'test_read.json').exists():raise FileNotFoundError('Run reader.py first')
    data=load(W/'test_read.json')
    for i,x in enumerate(data):
        cache=dict(zip(x['docs'],x['candidates']))
        x['docs']=[docs[j] for j in idx[i,:2]]+[x['docs'][2]]
        x['scores']=sim[i,idx[i,:2]].tolist()
        x['rank']=int(np.where(idx[i]==i)[0][0])+1
        x['candidates']=[cache[d] if d in cache else ans[x['q'],d] for d in x['docs']]
    save(W/'expanded_read.json',data)
    from evidence import make
    make('expanded')

