from pathlib import Path
import sys
R=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(R/'routing-v1'),str(R/'mechanism-v1')]
from tiny import Tiny
from study import L,e,read,S
sys.path.insert(0,str(R.parents[1]/'Q-LRG-crop'))
from scripts.crop_fusion import FusionQwen
import torch,json
torch.set_num_threads(1)
torch.manual_seed(42)
t=Tiny()
m=object.__new__(FusionQwen)
m.__dict__.update(t.__dict__)
im=read(S/'eval_manifest.json')['images'][0]
b=t.prepare(e.load_image(L,im),'question')
b['pixel_values']=b['pixel_values'].repeat(2,1)
b['image_grid_thw']=b['image_grid_thw'].repeat(2,1)
b['input_ids']=torch.tensor([[1,97]+[99]*35+[98,97]+[99]*35+[98,7,8]])
b['attention_mask']=torch.ones_like(b['input_ids'])
with torch.no_grad():
 f=list(m.encode_views(b))
 assert len(f)==2
 try:m.prefill_logits(b,torch.cat(f))
 except ValueError as ex:assert 'Feature count' in str(ex)
 else:raise AssertionError('Old failing path should fail')
 a=m.prefill_logits(b);z=m.prefill_logits(b,f)
 assert torch.equal(a,z)
 with m.replacement(b,f):
  output=m.model.generate(**b,max_new_tokens=8,min_new_tokens=8,do_sample=False,pad_token_id=0)
 assert output.size(1)==b['input_ids'].size(1)+8
assert 'get_image_features' not in vars(m.model.model)
print(json.dumps(dict(synthetic=True,images=2,tokens=[len(x) for x in f],prefill_identity=True,decode8=True,old_bug_reproduced=True)))
