"""Restore the fixed sample from the official MLQA release. Accept a local JSON path."""
import sys,hashlib,zipfile,urllib.request,shutil
from common import *
from fresh import Encoder
import numpy as np

def fetch(url,dest,digest=None):
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        with urllib.request.urlopen(url,timeout=180) as src,tmp.open('wb') as fp:
            shutil.copyfileobj(src,fp)
        if digest and hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:raise ValueError(url)
        tmp.replace(dest)
    if digest and hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:raise ValueError(str(dest))

if __name__=='__main__':
    base='https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/'
    fetch(base+'onnx/model_quantized.onnx',W/'model.onnx','f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193')
    fetch(base+'tokenizer.json',W/'tokenizer.json','0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39')
    if len(sys.argv)>1:
        raw=Path(sys.argv[1]).read_bytes()
    else:
        fetch('https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip',W/'MLQA.zip')
        with zipfile.ZipFile(W/'MLQA.zip') as z:
            raw=z.read(next(n for n in z.namelist() if n.endswith('test-context-en-question-hi.json')))
    if hashlib.sha256(raw).hexdigest()!='a82996e1ea117f17c7ea7006847d2f8c09476f0181c793206e47fc181708cc66':
        raise ValueError('Expected MLQA v1 English context, Hindi question test file')
    lookup={q['id']:dict(id=q['id'],title=a['title'],question=q['question'],passage=p['context'])
        for a in json.loads(raw)['data'] for p in a['paragraphs'] for q in p['qas']}
    held=load(Path(__file__).with_name('holdout.json'))
    pool=[lookup[x['id']] for x in held]
    save(W/'pool.json',pool)
    enc=Encoder()
    docs=enc.encode(['passage: '+x['passage'] for x in pool])
    np.save(W/'docs.npy',docs)
    sim=enc.encode(['query: '+x['question'] for x in pool])@docs.T
    order=np.argsort(-sim,axis=1)
    ranks=(order==np.arange(len(pool))[:,None]).argmax(1)+1
    print('Rank matches:',sum(ranks==[x['rank'] for x in held]),'/',len(pool))
    score=np.take_along_axis(sim,order,axis=1)
    save(E/'replication.json',[dict(id=x['id'],rank=int(r),gap=float(s[0]-s[1]),top=float(s[0])) for x,r,s in zip(pool,ranks,score)])

