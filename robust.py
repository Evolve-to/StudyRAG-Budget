"""Article bootstrap with policy reassignment at the 20% operating point."""
from common import *
import numpy as np
from report import select

def run(filename='holdout.json'):
    data=load(Path(__file__).with_name(filename))
    rank,gap,top=(np.array([x[k] for x in data]) for k in ['rank','gap','top'])
    n=len(data)
    rng=np.random.default_rng(42)
    def compare(ix):
        second=(rank[ix]==2).astype(float)
        k=round(len(ix)*.2)
        gap_hit=second*select(gap[ix],k)
        low_hit=second*select(top[ix],k)
        return [(gap_hit-second*k/len(ix)).mean()*100,(gap_hit-low_hit).mean()*100]
    boot=np.array([compare(rng.integers(n,size=n)) for _ in range(5000)])
    print('gap - [random,low]',compare(np.arange(n)),np.quantile(boot,[.025,.975],axis=0))
    a=load(Path(__file__).with_name('observations.json'))
    print('seen,oracle',sum(r['seen'] and not r['C0'] and r['O'] for r in a))
    for key in ('C0','F','policy_all'):
        ordered=sorted(a,key=lambda v:v['conf'],reverse=True)
        print('fixed initial confidence',key,[round(100*np.mean([1-v[key] for v in ordered[:k]]),3) for k in [320,360,400]])
    assert len(set(r['id'] for r in data))==n
    assert len(a)==len(set(x['group'] for x in a))==400
    assert all(r['policy_all']==r['C0'] or r['policy_all']==r['policy_allraw'] for r in a)
    assert all(r['F']==(r['policy_all'] if r['risk'] else r['C0']) for r in a)
if __name__=='__main__':
    for f in ('holdout.json','expanded.json','batch8.json'):
        print(f)
        run(f)
