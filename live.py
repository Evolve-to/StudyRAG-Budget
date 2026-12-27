"""Live, two-step reading. The first endpoint never invokes the second reader."""
import time,secrets
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlsplit,parse_qs
from common import *
from policy import *
from evidence import inputs
from fresh import Encoder
from reader import Reader

class Live:
    def __init__(self):
        self.pool=load(W/'pool.json')
        self.docs=np.load(W/'docs.npy')
        self.enc=Encoder()
        self.reader=Reader()
        self.model=Policy(data('dev'))
        self.jobs=OrderedDict()
    def start(self,q):
        t=time.perf_counter()
        scores=self.docs@self.enc.encode(['query: '+q])[0]
        ids=np.argsort(-scores)[:2]
        docs=[self.pool[j]['passage'] for j in ids]
        first=self.reader.read([(q,docs[0])])[0]
        s=scores[ids].tolist()
        x,edges=inputs(q,s[:1],docs[:1],[first])
        confidence=self.model.confidence(np.array(x))[0]
        value=-self.model.priority(np.array(x),np.array(s[1:]))['calibrated'][0]
        key=secrets.token_hex(12)
        self.jobs[key]=(q,docs,first,s,ids)
        if len(self.jobs)>64:self.jobs.popitem(last=False)
        return dict(id=key,score=s,value=value,confidence=float(confidence),span=first,
          title=self.pool[ids[0]]['title'],doc=docs[0],edges=edges,ms=round(1000*(time.perf_counter()-t)))
    def expand(self,key):
        t=time.perf_counter()
        q,docs,first,s,ids=self.jobs[key]
        second=self.reader.read([(q,docs[1])])[0]
        x,edges=inputs(q,s,docs,[first,second])
        conf=self.model.confidence(np.array(x))
        swap=bool(self.model.choose(np.array([x]),[edges[-1][1]=='same'])[0])
        return dict(span=second,title=self.pool[ids[1]]['title'],doc=docs[1],edges=edges,
          confidence=float(conf[1]),swap=swap,answer=(second if swap else first)['text'],ms=round(1000*(time.perf_counter()-t)))

class Page(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        url=urlsplit(self.path)
        p=parse_qs(url.query)
        try:
            if url.path=='/':
                result=Path(__file__).with_name('live.html').read_bytes()
                mime='text/html'
            else:
                if url.path=='/start':
                    q=p['q'][0].strip()
                    if not q or len(q)>256 or len(app.reader.tok.encode(q))>180:raise ValueError
                    result=app.start(q)
                elif url.path=='/expand':result=app.expand(p['id'][0])
                elif url.path=='/stats':result=load(E/'test_summary.json')
                elif url.path=='/example':result=app.pool[int(p.get('i',['27'])[0])]['question']
                else:return self.send_error(404)
                mime='application/json'
                result=json.dumps(result,ensure_ascii=False).encode()
        except (KeyError,ValueError,IndexError):return self.send_error(400)
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(result)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(result)
if __name__=='__main__':
    app=Live()
    print('http://127.0.0.1:8766/',flush=True)
    HTTPServer(('127.0.0.1',8766),Page).serve_forever()

