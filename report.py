"""Recompute all paired effects without models or network."""
import numpy as np
from common import *
def ci(delta,groups):
    rng=np.random.default_rng(42)
    g=np.unique(groups,return_inverse=True)[1]
    n=np.bincount(g)
    d=np.bincount(g,weights=delta)
    ix=rng.integers(len(n),size=(5000,len(n)))
    return np.round(100*np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975]),3).tolist()
def select(v,k):
    mask=np.zeros(len(v),bool)
    mask[np.argsort(v,kind='stable')[:k]]=True
    return mask
def main():
    obs=load(Path(__file__).with_name('observations.json'))
    a={k:np.array([r[k] for r in obs]) for k in obs[0]}
    b=a['C0'];g=a['group']; budget=int(a['risk'].sum())
    print('articles',len(set(g)),'risk',budget,'seen',a['seen'].sum(),'seen wrong',sum((b==0)&(a['seen']==1)))
    print('method,correct,f1%,gains,losses,CI,mean tokens')
    for m in ['Bx','C0','O','Graw','G','Fraw','F','policy_random','policy_risk','policy_allraw','policy_all']:
        x=a[m];d=x-b
        if m in ('Bx','F','policy_all'):
            print('F1 delta CI (pp)',m,ci(a[m+'F1']-a['C0F1'],g))
        print(m,x.sum(),round(a[m+'F1'].mean()*100,2),sum(d>0),sum(d<0),ci(d,g),'-' if m.endswith('raw') else round(a[m+'cost'].mean(),1))
    print('r1',a['Bxtop'].sum(),a['C0top'].sum(),ci(a['C0top']-a['Bxtop'],g))
    for m,mask in [('risk',a['risk']==1),('gap',select(a['gap'],budget)),('conf',select(a['conf'],budget))]:
        print(m,'errors',sum(mask&(b==0)))
        for k in ['policy_allraw','policy_all']:
            d=(a[k]-b)*mask
            print(k,sum(d>0),sum(d<0),ci(d,g))
    for k in ['F','policy_all']:
        print('raw x decision',k,[(i,j,int(sum(((a[k+'raw']-b)==i)&((a[k]-b)==j)))) for i in [-1,0,1] for j in [-1,0,1]])
    ext=load(Path(__file__).with_name('holdout.json'))
    rank=np.array([v['rank'] for v in ext])
    print('fresh N,R1,R2',len(rank),sum(rank==1),sum(rank<=2))
    curve=[]
    for pct in [0,10,20,30,40,50,75,100]:
        k=round(len(rank)*pct/100)
        gap=select([x['gap'] for x in ext],k)
        low=select([x['top'] for x in ext],k)
        second=(rank==2).astype(int)
        diff=second*(gap-k/len(rank))
        rec=lambda m: round(100*((rank==1)+second*m).mean(),3)
        row=[pct,k,rec(k/len(rank)),rec(low),rec(gap),int(sum(second*gap)),round(float(diff.mean()*100),3)]
        print(row);curve.append(row)
    save(E/'curve.json',curve)
if __name__=='__main__':main()

