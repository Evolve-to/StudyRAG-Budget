"""Run loopback HTTP checks and optional synchronized, single-query timing."""
import argparse
import json
import time
from http.server import HTTPServer
from threading import Thread
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import torch
import live_v3 as live
from common import E, save


def benchmark(app):
    def sync():
        if app.reader.device == 'cuda':
            torch.cuda.synchronize()

    questions = app.corpora['zh']['pool']
    indexes = np.random.default_rng(42).choice(len(questions), 110, replace=False)
    times = []
    for i in indexes:
        sync()
        start = time.perf_counter()
        v = app.start(questions[i]['question'], lang='zh')
        sync()
        mid = time.perf_counter()
        app.expand(v['id'])
        sync()
        end = time.perf_counter()
        times.append([(mid-start)*1000, (end-mid)*1000])
    x = np.array(times[10:])
    report = dict(device=app.reader.device, warmup=10, n=100, seed=42,
                  start_mean_ms=float(x[:,0].mean()), expand_mean_ms=float(x[:,1].mean()),
                  both_mean_ms=float(x.sum(axis=1).mean()), both_median_ms=float(np.median(x.sum(axis=1))),
                  both_p95_ms=float(np.percentile(x.sum(axis=1),95)), samples_ms=x.tolist())
    save(E / 'live_timing.json', report)
    print({k: v for k, v in report.items() if k != 'samples_ms'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    live.app = live.LiveVoICEV()
    with HTTPServer(('127.0.0.1', 0), live.Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        root = f'http://127.0.0.1:{server.server_port}/'

        def request(action, **params):
            with urlopen(root+action+'?'+urlencode(params), timeout=120) as response:
                return json.load(response)

        try:
            with urlopen(root, timeout=10) as page:
                assert b'StudyRAG' in page.read()
            assert request('stats')['models']['mminilm']['splits']['test_v3']['n'] == 1215
            for lang, i, target in [('zh',862,'1978'), ('zh',263,'Microsoft'), ('hi',238,'CMMI')]:
                item = request('example', lang=lang, i=i)
                first = request('start', lang=lang, q=item['q'])
                assert first['lang'] == lang
                assert first['recommend_escalate'] == (i != 263)
                answer = first['span0']['text']
                if first['recommend_escalate']:
                    answer = request('expand', id=first['id'])['final_answer']
                print(lang, i, first['recommend_escalate'], answer, flush=True)
                if answer.strip().casefold() != target.casefold():
                    raise ValueError(f'Example {lang}/{i} expected {target}, got {answer}')
        finally:
            server.shutdown()
            thread.join()
    if args.benchmark:
        benchmark(live.app)


if __name__ == '__main__':
    main()
