"""Frozen multilingual BERT reader. Candidates are decoded without reference answers."""
from common import *
import torch,numpy as np,time,hashlib
from transformers import BertTokenizerFast,BertForQuestionAnswering
from prepare import fetch

def assets():
    root=W/'reader'
    root.mkdir(exist_ok=True)
    url='https://huggingface.co/mrm8488/bert-multi-cased-finetuned-xquadv1/resolve/610161fac355eac3e06ac622d376e178a948a5d0/'
    for name in ['config.json','vocab.txt','tokenizer_config.json','model.safetensors']:
        fetch(url+name,root/name,'52ba2556e2f374994aa6d05b38494862406c85a11b2e54d516f6d66990b0808b' if name.endswith('safetensors') else None)
    return root

class Reader:
    def __init__(self):
        torch.set_num_threads(8)
        root=assets()
        self.tok=BertTokenizerFast.from_pretrained(str(root),do_lower_case=False,local_files_only=True)
        self.net=BertForQuestionAnswering.from_pretrained(str(root),local_files_only=True,use_safetensors=True).eval()
    @torch.inference_mode()
    def read(self,pairs):
        batch=self.tok([q for q,d in pairs],[d for q,d in pairs],padding=True,truncation='only_second',max_length=384,
                       return_offsets_mapping=True,return_tensors='pt',stride=128,return_overflowing_tokens=True)
        offsets=batch.pop('offset_mapping').numpy()
        which=batch.pop('overflow_to_sample_mapping').numpy()
        out=self.net(**batch)
        result=[None]*len(pairs)
        for i,j in enumerate(which):
            doc=pairs[j][1]
            valid=np.array([v==1 for v in batch.sequence_ids(i)])
            if not valid.any():raise ValueError('No passage tokens available')
            a=out.start_logits[i].numpy();b=out.end_logits[i].numpy()
            span=a[:,None]+b[None,:]
            idx=np.arange(len(a))
            ok=valid[:,None]&valid[None,:]&(idx[:,None]<=idx[None,:])&(idx[:,None]+30>idx[None,:])
            span[~ok]=-np.inf
            u,v=np.unravel_index(span.argmax(),span.shape)
            score=float(span[u,v])
            if result[j] is None or score>result[j]['logit']:
                lo,hi=int(offsets[i,u,0]),int(offsets[i,v,1])
                span[u,v]=-np.inf
                # Margin within the winning window. Overlapping spans are allowed.
                result[j]=dict(text=doc[lo:hi],logit=score,margin=score-max(-100.,float(span.max())),lo=lo,hi=hi)
        return result

if __name__=='__main__':
    reader=Reader()
    for part in ['dev','test']:
        source=load(W/(part+'_inputs.json'))
        pairs=sorted(set((x['q'],d) for x in source for d in x['docs']),key=lambda p:(len(p[1]),p))
        answers={}
        t=time.time()
        for i in range(0,len(pairs),8):
            chunk=pairs[i:i+8]
            answers.update(zip(chunk,reader.read(chunk)))
            if i%400==0:print(part,i,len(pairs),time.time()-t,flush=True)
        for x in source:x['candidates']=[answers[x['q'],d] for d in x['docs']]
        save(W/(part+'_read.json'),source)
        print(part,'done',time.time()-t,flush=True)
