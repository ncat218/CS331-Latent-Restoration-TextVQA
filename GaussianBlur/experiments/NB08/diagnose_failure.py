"""Replay C only from seed to inspect the first invalid update; no checkpoint writes."""
from pathlib import Path

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
source = (project / 'experiment08.py').read_text()
assert "ARMS = ('full', 'single_level', 'no_spatial')" in source
source = source.replace("ARMS = ('full', 'single_level', 'no_spatial')",
                        "ARMS = ('no_spatial',)")
assert "assert stat['skipped'] == 0 and stat['n_nonfinite_loss'] == 0" in source
source = source.replace("assert stat['skipped'] == 0 and stat['n_nonfinite_loss'] == 0",
    "if stat['skipped'] or stat['n_nonfinite_loss']:\n"
    "            print('INVALID_UPDATE', arm, step+1, keys, stat, flush=True)\n"
    "            raise RuntimeError('diagnostic captured invalid update')")
source = source.replace("if last.is_file():", "if False and last.is_file():")
source = source.replace("append_jsonl(WORK / 'logs' / arm / 'train.jsonl', row)", "pass  # no log writes")
source = source.replace("CK.save_ckpt(checkpoint_state(arm, enhancer, optimizer, scheduler,",
                        "CK.save_ckpt(checkpoint_state(arm, enhancer, optimizer, scheduler,")
assert "train_arm(arm)" in source
exec(compile(source, '<Notebook08 diagnostic replay>', 'exec'), {'__name__': '__main__'})
