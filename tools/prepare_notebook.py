"""Generate a path-only notebook copy outside the source repository."""
from pathlib import Path
import argparse,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--notebook',required=True);p.add_argument('--input-root',required=True)
    p.add_argument('--work-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output).resolve();assert not out.is_relative_to(ROOT)
    data=json.loads(Path(a.notebook).read_text(encoding='utf-8-sig'))
    for c in data.get('cells',[]):
        if c.get('cell_type')=='code':
            code=''.join(c.get('source',[])).replace('/kaggle/input',Path(a.input_root).resolve().as_posix()).replace('/kaggle/working',Path(a.work_root).resolve().as_posix())
            c['source']=code.splitlines(keepends=True);c['outputs']=[];c['execution_count']=None
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
    print('Prepared notebook with local data/work paths',out)
if __name__=='__main__':main()
