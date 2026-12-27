"""Local-only evidence retrieval and paired experiment dashboard."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlsplit,parse_qs
from common import *
from report import select
import numpy as np
import time

HERE=Path(__file__).parent
held=load(HERE/'holdout.json')
obs=load(HERE/'observations.json')
ranks=np.array([r['rank'] for r in held])
gaps=np.array([r['gap'] for r in held])
def budget(pct):
    k=round(len(held)*pct/100)
    mask=select(gaps,k)
    return dict(n=len(held),k=k,base=int(sum(ranks==1)),gain=int(sum(mask&(ranks==2))),
        expected=float(sum(ranks==2)*k/len(held)),cut=float(max(gaps[mask])) if k else -1)
def replay(allq):
    m='policy_all' if allq else 'F'
    def transitions(name):
        d=[r[name]-r['C0'] for r in obs]
        return [d.count(1),d.count(-1)]
    return dict(n=len(obs) if allq else sum(r['risk'] for r in obs),before=transitions(m+'raw'),
                after=transitions(m),tokens=round(sum(r[m+'cost'] for r in obs)/len(obs),1))
def search(q):
    start=time.perf_counter()
    scores=docs@enc.encode(['query: '+q])[0]
    idx=np.argsort(-scores)[:2]
    return dict(ms=round((time.perf_counter()-start)*1000,1),gap=float(scores[idx[0]]-scores[idx[1]]),
        hits=[dict(title=pool[i]['title'],text=pool[i]['passage'],score=float(scores[i])) for i in idx])
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u=urlsplit(self.path)
        p=parse_qs(u.query)
        if u.path=='/':
            data=(HERE/'index.html').read_bytes()
            typ='text/html'
        else:
            typ='application/json'
            try:
                if u.path=='/search':
                    q=p['q'][0].strip()
                    if not q or len(q)>512: raise ValueError
                    res=search(q)
                elif u.path=='/budget':
                    pct=int(p['p'][0])
                    if not 0<=pct<=100:raise ValueError
                    res=budget(pct)
                elif u.path=='/replay':res=replay(p.get('all')==['1'])
                elif u.path=='/example':res=pool[27]['question']
                else:return self.send_error(404)
            except (KeyError,ValueError):return self.send_error(400)
            data=json.dumps(res,ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
if __name__=='__main__':
    pool=load(W/'pool.json')
    assert [x['id'] for x in pool]==[v['id'] for v in held]
    docs=np.load(W/'docs.npy')
    from fresh import Encoder
    enc=Encoder()
    print('http://127.0.0.1:8765',flush=True)
    HTTPServer(('127.0.0.1',8765),Handler).serve_forever()


