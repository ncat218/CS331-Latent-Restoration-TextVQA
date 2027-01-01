from pathlib import Path
import sys,os,runpy,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.configuration import read_paths,checkpoint
p=argparse.ArgumentParser()
p.add_argument('--paths');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=7860);p.add_argument('--check',action='store_true')
a=p.parse_args()
paths=read_paths(a.paths)
for k in ['A_S1b','A_S1b_blur','B_NB06']:checkpoint(paths,k)
if a.check:print('Demo checkpoint files found; available manifest checksums verified. Unconfirmed hashes remain listed in the manifest. GPU and server not started.');raise SystemExit()
if not os.environ.get('DEMO_ACCESS_TOKEN'):raise ValueError('Set DEMO_ACCESS_TOKEN locally. Do not commit it.')
if a.paths:os.environ['CS331_PATHS']=str(Path(a.paths).resolve())
os.environ['DEMO_HOST']=a.host;os.environ['DEMO_PORT']=str(a.port)
runpy.run_path(str(ROOT/'demo/server.py'),run_name='__main__')
