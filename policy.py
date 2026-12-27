"""Stage 1 sees only first-answer features, retrieval scores and encoded lengths."""
from pathlib import Path
from common import load
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

def data(name):
    return load(Path(__file__).with_name(name+'_pairs.json'))

def arrays(rows):
    features=np.asarray([r['features'] for r in rows])
    y=np.asarray([r['em_f1'] for r in rows])
    ranks=np.asarray([r['rank'] for r in rows])
    cost=np.asarray([r['cost'] for r in rows])
    return features,y,ranks,cost

def before(first,second_similarity):
    return np.column_stack((first[:,0],first[:,0]-second_similarity,first[:,1:]))

class Policy:
    def __init__(self,dev,rule=True,regularization=1):
        self.rule=rule
        x,y,r,c=arrays(dev)
        z=before(x[:,0],x[:,1,0])
        self.scale=StandardScaler().fit(z)
        z=self.scale.transform(z)
        self.centres=np.array([z[r!=2].mean(0),z[r==2].mean(0)])
        self.target=LogisticRegression(C=regularization).fit(z,r==2)
        self.risk=LogisticRegression(C=regularization).fit(z,y[:,0,0]==0)
        f=self.transform(x.reshape(-1,4))
        self.reader_scale=StandardScaler().fit(f)
        self.reader=LogisticRegression(C=regularization).fit(self.reader_scale.transform(f),y[:,:2,0].ravel())
    def transform(self,x):
        return x if self.rule else x[:,:3]
    def priority(self,first,second_similarity):
        z=self.scale.transform(before(first,second_similarity))
        dist=((z[:,None,:]-self.centres)**2).sum(-1)
        return dict(gap=first[:,0]-second_similarity,low=first[:,0],risk=-self.risk.predict_proba(z)[:,1],
                    prototype=dist[:,1]-dist[:,0],calibrated=-self.target.predict_proba(z)[:,1])
    def confidence(self,x):
        f=self.reader_scale.transform(self.transform(x.reshape(-1,4)))
        return self.reader.predict_proba(f)[:,1].reshape(x.shape[:-1])
    def choose(self,features,same):
        p=self.confidence(features)
        return (~np.asarray(same,dtype=bool))&(p[:,1]>p[:,0])

def first_k(key,k):
    ids=np.argsort(key,kind='stable')[:k]
    chosen=np.zeros(len(key),bool)
    chosen[ids]=True
    return chosen

def pack(values,costs,limit):
    """Exact 0-1 knapsack with a packed traceback. On ties preserve the earlier subset."""
    if np.any(np.asarray(costs)<=0) or limit<0:raise ValueError('invalid budget')
    dp=np.zeros(limit+1)
    trace=[]
    for value,cost in zip(values,costs):
        if cost>limit:
            trace.append(None)
            continue
        alt=dp[:limit+1-cost]+value
        flag=alt>dp[cost:]
        trace.append(np.packbits(flag,bitorder='little'))
        np.maximum(dp[cost:],alt,out=dp[cost:])
    selected=np.zeros(len(costs),bool)
    remain=limit
    for j in range(len(costs)-1,-1,-1):
        pos=remain-costs[j]
        if pos>=0 and (trace[j][pos//8]>>(pos%8))&1:
            selected[j]=True
            remain=pos
    assert np.isclose(values[selected].sum(),dp[-1])
    return selected

def greedy(priority,costs,limit):
    chosen=np.zeros(len(priority),bool)
    for i in np.argsort(priority,kind='stable'):
        if costs[i]<=limit:
            chosen[i]=True
            limit-=costs[i]
    return chosen

