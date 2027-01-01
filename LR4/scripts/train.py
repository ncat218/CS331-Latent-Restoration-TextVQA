"""Fresh matched LR4 training, reusing archived experiment.py without altering its objective."""
from pathlib import Path
import sys,json,argparse,copy
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.configuration import read_paths
def main():
    p=argparse.ArgumentParser();p.add_argument('--paths');p.add_argument('--run-dir',required=True);p.add_argument('--domain',choices=['LR4','BLUR','MIX'],default='LR4')
    a=p.parse_args();paths=read_paths(a.paths)
    source=ROOT/'LR4/src/snapshots/qlrg-checkpoint-matrix-3ca5992'
    worker=ROOT/'LR4/experiments/post_report/mixture-20261214/source'
    sys.path[:0]=[str(worker),str(source)]
    import experiment as e
    from support import read,write,bind,digest,file_hash
    from qlrg.s1_manifests import build_s1_manifests,read_s1_manifests
    run=Path(a.run_dir).resolve();run.mkdir(parents=True,exist_ok=True)
    assert not run.is_relative_to(ROOT),'Training output belongs outside the submission repository'
    binding=copy.deepcopy(read(ROOT/'LR4/experiments/post_report/mixture-20261214/binding.json'))
    cfg=binding['config'];cfg['source_snapshot']=str(source);cfg['checkpoint_writes_per_arm']=5
    binding['paths'].update(textvqa=paths['textvqa'],hf_hub=paths['hf_hub'],textocr=paths['textocr'])
    dataset=run/'datasets';build_s1_manifests(Path(paths['textvqa']),dataset,binding['recipe']['seed'])
    manifests,_=read_s1_manifests(dataset,Path(paths['textvqa']))
    for kind,name in [('train','train_inner'),('eval','val_inner')]:
        ims=manifests[name]['images']
        if digest(ims)!=binding[kind+'_hash']:raise ValueError('Dataset differs from recorded matched study')
        bind(run/(kind+'_manifest.json'),dict(images=ims))
    for f,h in binding['source_hashes'].items():assert file_hash(source/f)==h,f
    bind(run/'binding.json',binding)
    write(run/'PORTABLE_PROVENANCE.json',dict(adapter='LR4/scripts/train.py',historical_worker='mixture-20261214/source/experiment.py',
      note='Fresh matched sampler, objective, optimizer and sparse checkpoint schedule; changed asset paths only'))
    e.train(run,a.domain)
if __name__=='__main__':main()
