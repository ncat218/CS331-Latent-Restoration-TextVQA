"""Inspect installed Qwen attention implementation without loading model weights."""
import inspect
import json
import transformers
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as model_module

names=[x for x in dir(model_module) if 'Attention' in x or 'DecoderLayer' in x]
result={'transformers':transformers.__version__,'module':model_module.__file__,
        'attention_classes':names,'class_signatures':{},'forward_source':{}}
for name in names:
    obj=getattr(model_module,name)
    if inspect.isclass(obj) and hasattr(obj,'forward'):
        result['class_signatures'][name]=str(inspect.signature(obj.forward))
        source=inspect.getsource(obj.forward)
        result['forward_source'][name]=source[:12000]
result['model_forward_signature']=str(inspect.signature(model_module.Qwen2_5_VLForConditionalGeneration.forward))
print(json.dumps(result,indent=2))
