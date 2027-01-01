"""CPU offload for saved VQA activations while keeping frozen weights on GPU."""
from __future__ import annotations

from functools import wraps

import torch


def wrap_vqa_loss(fn):
    """Offload non-leaf tensors saved for backward during a VQA forward.

    Frozen model weights are leaf tensors and remain on their original device.
    The CPU copies retain dtype and values; unpack restores the original device.
    """
    if getattr(fn, "_activation_offload07", False):
        return fn

    parameter_storages = None

    def pack(tensor):
        detached = tensor.detach()
        is_weight_view = (parameter_storages is not None and
                          tensor.untyped_storage().data_ptr() in parameter_storages)
        if tensor.device.type == "cuda" and not tensor.is_leaf and not is_weight_view:
            return (tensor.device, detached.to("cpu"))
        return detached

    def unpack(saved):
        if isinstance(saved, tuple):
            device, tensor = saved
            return tensor.to(device)
        return saved

    @wraps(fn)
    def wrapped(*args, **kwargs):
        nonlocal parameter_storages
        if parameter_storages is None:
            model = args[0]
            parameter_storages = ({p.untyped_storage().data_ptr() for p in model.parameters()}
                                  if hasattr(model, "parameters") else set())
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            return fn(*args, **kwargs)

    wrapped._activation_offload07 = True
    return wrapped
