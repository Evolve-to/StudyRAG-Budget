"""Build disjoint English passage indexes for Hindi questions and paired reader inputs."""
from common import *
from fresh import Encoder
import numpy as np
import hashlib,zipfile,sys

def source(split):
    name=split+'-context-en-question-hi.json'
    if len(sys.argv)>1:raw=(Path(sys.argv[1])/name).read_bytes()
    elif (W/'MLQA.zip').exists():
        with zipfile.ZipFile(W/'MLQA.zip') as z:raw=z.read(next(n for n in z.namelist() if n.endswith(name)))
    else:raw=locate(name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==dict(dev='b2476e60901c6ac2a37c08b453a372cc6734ec980e75ba66a9aacdc0617a074a',test='a82996e1ea117f17c7ea7006847d2f8c09476f0181c793206e47fc181708cc66')[split]
    return [(q['id'],a['title'],p['context'],q['question'],[v['text'] for v in q['answers']]) for a in json.loads(raw)['data'] for p in a['paragraphs'] for q in p['qas']]

if __name__=='__main__':
    test=load(W/'pool.json')
    titles={p['title'] for p in test}
    docs={p['passage'] for p in test}
    ids={p['id'] for p in test}
    dev=[x for x in source('dev') if x[1] not in titles and x[2] not in docs and x[0] not in ids]
    test=sorted(x for x in source('test') if x[0] in ids)
    assert len(test)==len(ids)
    enc=Encoder()
    for part,data in [('dev',dev),('test',test)]:
        corpus=list(dict.fromkeys(x[2] for x in data))
        print(part,len(data),len(corpus),len(set(x[1] for x in data)),flush=True)
        d=enc.encode(['passage: '+s for s in corpus])
        q=enc.encode(['query: '+x[3] for x in data])
        sim=q@d.T
        order=np.argsort(-sim,axis=1)
        samples=[]
        for i,(uid,title,doc,query,refs) in enumerate(data):
            idx=order[i,:2]
            samples.append(dict(uid=uid,title=title,q=query,refs=refs,docs=[corpus[j] for j in idx]+[doc],
              scores=sim[i,idx].tolist(),rank=1+int(np.where(order[i]==corpus.index(doc))[0][0])))
        save(W/(part+'_inputs.json'),samples)
        if part=='test':
            assert [x['rank'] for x in samples]==[x['rank'] for x in load(Path(__file__).with_name('holdout.json'))]

