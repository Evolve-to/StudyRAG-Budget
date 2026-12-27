"""Paired answer-level evaluation. The test labels are used only for scoring."""
from policy import *
from common import E,save
from scipy.stats import binomtest

def compare(name,verbose=True):
    dev=data('dev')
    rows=data(name)
    model=Policy(dev)
    x,y,rank,cost=arrays(rows)
    n=len(rank)
    k=round(.2*n)
    limit=int(.2*cost.sum())
    keys=model.priority(x[:,0],x[:,1,0])
    same=np.array([v['same'] for v in rows])
    raw=(x[:,1,1]>x[:,0,1])&~same
    learned=model.choose(x,same)
    no_rule=Policy(dev,rule=False).choose(x,same)
    full=np.ones(n,bool)
    zero=~full
    first=y[:,0]
    base=first[:,0]
    res={}
    def add(label,mask,swap=learned):
        pred=np.where((mask&swap)[:,None],y[:,1],first)
        delta=pred[:,0]-base
        hits=(rank==1)|((rank==2)&mask)
        res[label]=[int(mask.sum()),int(cost[mask].sum()),int(hits.sum()),int(sum(mask&(base==0)&(y[:,1,0]==1))),
                    int((delta>0).sum()),int((delta<0).sum()),int(sum(pred[:,0])),round(100*pred[:,0].mean(),3),round(100*pred[:,1].mean(),3)]
    add('first',zero)
    for key,v in keys.items():
        mask=first_k(v,k)
        add(key,mask)
        add(key+'_span',mask,raw)
    main=first_k(keys['calibrated'],k)
    add('no_rule_choice',main,no_rule)
    add('all',full)
    add('all_span',full,raw)
    values=-keys['calibrated']
    for key,pr in [('low',keys['low']),('gap',keys['gap']),('value',-values),('density',-values/cost)]:
        add('token_'+key,greedy(pr,cost,limit))
    optimal=pack(values,cost,limit)
    add('knapsack',optimal)
    curve=[]
    for pct in [0,10,20,30,40,50,75,100]:
        chosen=first_k(-values,round(pct*n/100))
        add('p'+str(pct),chosen)
        curve.append([pct]+res.pop('p'+str(pct)))
    # Resample paired article records and rerun the fixed-size allocation.
    rng=np.random.default_rng(42)
    stats=[]
    for _ in range(5000):
        ix=rng.integers(n,size=n)
        a=first_k(-values[ix],k)&learned[ix]
        b=first_k(keys['gap'][ix],k)&raw[ix]
        diff=y[ix,1]-first[ix]
        gain=(diff*a[:,None]).mean(0)
        stats.append([gain[0],gain[1],gain[0]-(diff[:,0]*b).mean(),((rank[ix]==2)*first_k(-values[ix],k)).mean(),gain[1]-(diff[:,1]*b).mean(), ((rank[ix]==2)*(first_k(-values[ix],k).astype(float)-k/n)).mean()])
    lo,hi=res['calibrated'][4:6]
    p=binomtest(lo,lo+hi).pvalue if lo+hi else 1.
    oracle=(y[:,1,0]>base)
    raw_gain=(y[:,1,0]-base)*learned
    random_expected=dict(added_hits=k/n*sum(rank==2),correctable=k/n*sum(oracle),net_change=k/n*sum(raw_gain),fixes=k/n*sum(raw_gain>0),losses=k/n*sum(raw_gain<0))
    metadata=dict(gold=y[:,2].mean(0).tolist(),rank2=int(sum(rank==2)),total_cost=int(cost.sum()),limit=limit,
        gain_available=int(sum(oracle)),first_hit_correct=int(sum((rank==1)&(base==1))),
        rank2_repair=int(sum(oracle&(rank==2))),in_main_repair=int(sum(main&oracle&(rank==2))),
        conflicts=int(x[:,0,3].sum()),rule_changes=int(sum(main&(learned!=no_rule))),
        random_expected=random_expected,p=p,
        intervals=np.round(np.quantile(stats,[.025,.975],axis=0)*100,4).tolist(),
        value_knapsack=float(values[optimal].sum()),value_greedy=float(values[greedy(-values/cost,cost,limit)].sum()))
    summary=dict(metrics=res,diagnostics=metadata,curve=curve)
    save(E/(name+'_summary.json'),summary)
    if verbose:
        print(name,metadata)
        for label,line in res.items():print(label,*line)
        print(curve)
    return summary
if __name__=='__main__':
    for name in ['test','expanded']:compare(name)
