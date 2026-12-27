from pathlib import Path
import json,os
BASE=Path(__file__).resolve().parent.parent
W=BASE/'work'
E=BASE/'experiments'
W.mkdir(exist_ok=True)
E.mkdir(exist_ok=True)
ROOT=Path(os.environ['STUDYRAG']) if 'STUDYRAG' in os.environ else next(BASE.parent.glob('课堂报告5*'),W)
def locate(name):
    return next(ROOT.rglob(name))
def read(name):
    return json.loads(locate(name).read_text(encoding='utf8'))
def rows(name):
    with locate(name).open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
def load(path):
    return json.loads(path.read_text(encoding='utf8'))
