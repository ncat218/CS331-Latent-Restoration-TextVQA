from dataclasses import dataclass
import numpy as np
import torch

from distill11 import polygon_token_mask,token_kd,visual_focus

torch.manual_seed(11)
student=torch.randn(6,13,requires_grad=True)
teacher=torch.randn(6,13)
assert abs(float(token_kd(student,student.detach())))<1e-5
loss=token_kd(student,teacher)
assert loss>0
loss.backward()
assert student.grad is not None and torch.isfinite(student.grad).all()
assert teacher.grad is None

feature=torch.randn(28,17,requires_grad=True)
mask=torch.ones(28)
same,diag=visual_focus(feature,feature.detach(),mask)
assert abs(float(same))<1e-5 and diag['valid_channels']==17
zero,diag=visual_focus(feature,feature.detach(),torch.zeros(28))
assert zero is None and diag['reason']=='insufficient_spatial_support'
constant,diag=visual_focus(torch.ones(28,17),torch.ones(28,17),mask)
assert constant is None and diag['reason']=='zero_norm_channels'

@dataclass
class Word:
    polygon_points:list

# A 28×28 source pixel square occupies exactly the top-left cell of a 2×2 grid.
words=[Word([0,0,27,0,27,27,0,27])]
projected,stats=polygon_token_mask(words,(0,0,56,56),(56,56),(2,2))
assert projected.shape==(4,) and projected[0]>.9 and np.all(projected[1:]<.1)
assert stats['nonzero_tokens']==1
print('DISTILL11_CPU_TESTS_PASSED')
