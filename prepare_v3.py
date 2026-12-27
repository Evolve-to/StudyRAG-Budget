"""Build both live indexes from official MLQA files and the published split IDs."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from common import W, load, save

HERE = Path(__file__).resolve().parent
ASSETS = load(HERE / 'assets.json')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def prepare_files(cache=None, bge=False):
    import requests
    for name, record in ASSETS.items():
        if not bge and 'bge-reranker' in name:
            continue
        dest = W / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if digest(dest) != record['sha256']:
                raise ValueError(f'Unexpected SHA256: {dest}. Back it up and move it aside.')
            continue
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            temp = Path(tmp) / 'download'
            if cache:
                src = cache / name
                if not src.is_file():
                    raise FileNotFoundError(src)
                shutil.copyfile(src, temp)
            else:
                print('Fetching', name, flush=True)
                with requests.get(record['url'], stream=True, timeout=(20, 120)) as resp:
                    resp.raise_for_status()
                    with temp.open('wb') as stream:
                        for chunk in resp.iter_content(1 << 20):
                            stream.write(chunk)
            if digest(temp) != record['sha256']:
                raise ValueError(f'Incorrect file: {name}. Check assets.json and retry.')
            temp.replace(dest)


def corpus(split):
    lang = 'zh' if split == 'blind_zhen_v3' else 'hi'
    part = 'dev' if split == 'dev_v3' else 'test'
    with zipfile.ZipFile(W / 'MLQA.zip') as z:
        items = json.loads(z.read(f'MLQA_V1/{part}/{part}-context-en-question-{lang}.json'))['data']
    lookup = {q['id']: dict(uid=q['id'], title=a['title'], q=q['question'],
                            gold_doc=p['context'], refs=[v['text'] for v in q['answers']])
              for a in items for p in a['paragraphs'] for q in p['qas']}
    order = load(HERE / 'v3_data' / (split + '.json'))
    pool = [lookup[row['uid']] for row in order]
    if len(set(x['uid'] for x in pool)) != len(pool):
        raise ValueError('Duplicate question ID')
    passages = list(dict.fromkeys(x['gold_doc'] for x in pool))
    if split == 'expanded_v3':
        titles = {x['title'] for x in pool}
        passages += sorted({p['context'] for a in items if a['title'] in titles
                            for p in a['paragraphs']} - set(passages))
    expected = {'dev_v3': (507, 423), 'test_v3': (1215, 1215),
                'expanded_v3': (1215, 2237), 'blind_zhen_v3': (1579, 1579)}
    if (len(pool), len(passages)) != expected[split]:
        raise ValueError(f'Unexpected corpus size: {split}')
    return pool, passages


def build():
    import numpy as np
    from fresh import Encoder
    enc = Encoder()
    for split, prefix in [('test_v3', ''), ('blind_zhen_v3', 'blind_zhen_')]:
        pool, passages = corpus(split)
        if not prefix:
            pool = [dict(id=x['uid'], title=x['title'], question=x['q'], passage=x['gold_doc'])
                    for x in pool]
        vectors = enc.encode(['passage: ' + d for d in passages])
        if len(vectors) != len(pool) or not np.isfinite(vectors).all():
            raise ValueError('Invalid embeddings')
        save(W / (prefix + 'pool.json'), pool)
        np.save(W / (prefix + 'docs.npy'), vectors)
        print(split, vectors.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='Read verified files from this directory without network')
    parser.add_argument('--bge', action='store_true', help='Also prepare the BGE reranker')
    parser.add_argument('--files-only', action='store_true')
    args = parser.parse_args()
    prepare_files(args.cache, args.bge)
    if not args.files_only:
        build()
