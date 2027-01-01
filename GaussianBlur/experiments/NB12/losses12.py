"""Auxiliary objectives on training-only TextOCR-derived targets."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def binary_loss(logits,target,weight):
    assert logits.shape==target.shape==weight.shape
    assert ((target>=0)&(target<=1)&(weight>=0)).all()
    per=F.binary_cross_entropy_with_logits(logits.float(),target.float(),reduction='none')
    return (per*weight).sum()/weight.sum().clamp_min(1)


def glyph_loss(logits,target,valid):
    """Soft categorical CE on synthetic overlapping glyph alpha, masked to word regions."""
    assert logits.shape==target.shape and target.ndim==3
    assert valid.shape==target.shape[1:]
    mass=target.sum(0)
    assert (mass[valid]>0).all(), 'Every supervised glyph cell must have class mass'
    normalized=target/mass.clamp_min(1e-6)[None]
    per=-(normalized*F.log_softmax(logits.float(),dim=0)).sum(0)
    return (per*valid).sum()/valid.sum().clamp_min(1)


def mask_metrics(logits,target,weight,threshold=.5):
    pred=logits.sigmoid()>=threshold
    truth=target>=threshold
    reliable=weight>=1
    tp=(pred&truth&reliable).sum().item()
    fp=(pred&~truth&reliable).sum().item()
    fn=(~pred&truth&reliable).sum().item()
    return {'dice':2*tp/max(2*tp+fp+fn,1),
            'iou':tp/max(tp+fp+fn,1),
            'precision':tp/max(tp+fp,1),
            'recall':tp/max(tp+fn,1),
            'weak_negative_predicted_positive_fraction':float(pred[weight<1].float().mean()) if (weight<1).any() else None}
