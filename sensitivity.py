"""Development supervision sensitivity. Group by article to avoid splitting passages."""
from policy import *
from common import W,E,save,load

def run():
    dev=data('dev')
    rows=data('test')
    x,y,r,c=arrays(rows)
    same=[a['same'] for a in rows]
    k=round(.2*len(r))
    stats=Policy(dev)
    mask=first_k(stats.priority(x[:,0],x[:,1,0])['calibrated'],k)
    first=y[:,0,0]
    risk=first_k(stats.priority(x[:,0],x[:,1,0])['risk'],k)
    print('initial errors: risk, calibrated',int(sum(risk&(first==0))),int(sum(mask&(first==0))))
    print('candidate Brier',np.mean((stats.confidence(x)-y[:,:2,0])**2))
    print('constant dev prior Brier',np.mean((arrays(dev)[1][:,:2,0].mean()-y[:,:2,0])**2))
    rng=np.random.default_rng(42)
    results=[]
    groups=np.asarray(load(Path(__file__).with_name('dev_groups.json')))
    for n in [50,100,150,217]:
        scores=[]
        for b in range(30 if n<217 else 1):
            chosen=np.isin(groups,rng.choice(np.unique(groups),n,replace=False))
            sub=[a for a,m in zip(dev,chosen) if m]
            model=Policy(sub)
            selection=first_k(model.priority(x[:,0],x[:,1,0])['calibrated'],k)
            swap=model.choose(x,same)
            pred=np.where(selection&swap,y[:,1,0],first)
            scores.append([len(sub),int(sum((r==2)&selection)),int(sum(pred-first))])
        a=np.array(scores)
        print(n,a.mean(0).round(2),a[:,2].min(),a[:,2].max(),a[:,2].std().round(3))
        results.append([n,scores])
    save(E/'sensitivity.json',results)
if __name__=='__main__':run()
