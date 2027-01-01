"""Verify the packaged inventory, Python syntax and checkpoint manifest structure on CPU."""
from pathlib import Path
import ast,csv,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def main():
    bad=[];count=0
    for p in ROOT.rglob('*.py'):
        if '.git' in p.parts or '.venv' in p.parts:continue
        try:ast.parse(p.read_text(encoding='utf-8-sig'));count+=1
        except Exception as e:bad.append([str(p.relative_to(ROOT)),str(e)])
    records=json.loads((ROOT/'docs/CHECKPOINT_MANIFEST.json').read_text())
    for x in records:
        h=x.get('sha256')
        if h and (len(h)!=64 or any(c not in '0123456789abcdef' for c in h)):bad.append([x['id'],'Invalid SHA-256'])
    with (ROOT/'docs/FILE_INVENTORY.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            p=ROOT/row['path']
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:bad.append([row['path'],'Inventory mismatch'])
    print(json.dumps(dict(python_files=count,errors=bad),indent=2))
    raise SystemExit(bool(bad))
if __name__=='__main__':main()
