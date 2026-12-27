"""Repeat the same query test with every other available passage of retained articles."""
from fresh import Encoder
from common import *
import sys,numpy as np
from report import select
if __name__=='__main__':
    pool=load(W/'pool.json')
    docs=np.load(W/'docs.npy')
    source=load(Path(sys.argv[1]))['data']
    titles=set(v['title'] for v in pool)
    known=set(v['passage'] for v in pool)
    extra=sorted({p['context'] for a in source if a['title'] in titles for p in a['paragraphs']}-known)
    enc=Encoder()
    print('extra',len(extra),flush=True)
    all_docs=np.vstack([docs,enc.encode(['passage: '+s for s in extra])])
    sim=enc.encode(['query: '+v['question'] for v in pool])@all_docs.T
    idx=np.argsort(-sim,axis=1)
    scores=np.take_along_axis(sim,idx,axis=1)
    ranks=(idx==np.arange(len(pool))[:,None]).argmax(1)+1
    gap=scores[:,0]-scores[:,1]
    print('passages',len(all_docs),'R1',sum(ranks==1),'second',sum(ranks==2),'gap',sum((ranks==2)&select(gap,243)),'low',sum((ranks==2)&select(scores[:,0],243)))
    save(E/'distractors.json',[dict(id=x['id'],rank=int(r),gap=float(g),top=float(s[0])) for x,r,g,s in zip(pool,ranks,gap,scores)])
