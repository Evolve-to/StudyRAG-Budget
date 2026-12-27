"""Frozen retrieval-only replication. Full archive rebuild only. Requires model assets and STUDYRAG."""
import json, random, time, re
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from common import *

def grams(t):
    t=re.sub(r'\s+',' ',t.lower().strip())
    return set(t[i:i+5] for i in range(len(t)-4))

def split():
    ban=set()
    for lang in ('en','en_dev','en_v1'):
        for p in rows('corpus_mlqa_'+lang+'.jsonl'):
            ban.add(p['title'])
    m=read('mlqa_split.json')
    for k in ('dev_titles','pilot_titles','v1_test_titles'):
        ban.update(m[k])
    seen=[grams(t['text']) for l in ('en','en_dev','en_v1') for t in rows('corpus_mlqa_'+l+'.jsonl')]
    pool=read('test-context-en-question-hi.json')['data']
    rng=random.Random(42)
    rng.shuffle(pool)
    out=[]
    for a in pool:
        if a['title'] in ban: continue
        p=rng.choice(a['paragraphs'])
        g=grams(p['context'])
        if any(min(len(g),len(h))>=.85*max(len(g),len(h)) and len(g&h)>=.85*len(g|h) for h in seen):continue
        q=rng.choice(p['qas'])
        out.append(dict(id=q['id'],title=a['title'],question=q['question'],passage=p['context']))
        seen.append(g)
        ban.add(a['title'])
    return sorted(out,key=lambda v:v['id'])

class Encoder:
    def __init__(self):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=6
        self.net=ort.InferenceSession(str(W/'model.onnx'),opt,providers=['CPUExecutionProvider'])
        self.t=Tokenizer.from_file(str(W/'tokenizer.json'))
        self.t.enable_truncation(max_length=512)
        self.t.enable_padding(pad_id=1,pad_token='<pad>')
    def encode(self, texts):
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        arr=[]
        for i in range(len(order)):
            tok=self.t.encode_batch([texts[j] for j in order[i:i+1]])
            ids=np.array([e.ids for e in tok],dtype=np.int64)
            mask=np.array([e.attention_mask for e in tok],dtype=np.int64)
            y=self.net.run(None,dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids)))[0]
            z=(y*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
            arr.extend(z/np.linalg.norm(z,axis=1,keepdims=True))
        return np.array(arr)[np.argsort(order)]

if __name__=='__main__':
    pool=split()
    print('Eligible',len(pool),flush=True)
    save(W/'pool.json',pool)
    enc=Encoder()
    t=time.perf_counter()
    d=enc.encode(['passage: '+x['passage'] for x in pool])
    np.save(W/'docs.npy',d)
    q=enc.encode(['query: '+x['question'] for x in pool])
    sim=q@d.T
    k=np.argsort(-sim,axis=1)
    score=np.take_along_axis(sim,k,axis=1)
    np.savez(W/'rank.npz',rank=k,score=score)
    print(time.perf_counter()-t)


