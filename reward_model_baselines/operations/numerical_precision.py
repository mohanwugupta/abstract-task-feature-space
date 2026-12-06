"""Diagnostic FP32 arithmetic with unchanged stored weights; opt-in only.

This is NOT activated in the frozen production adapter. Use with eval() and
inference_mode(). A future production revision requires its own frozen pilot.
"""
from contextlib import contextmanager
from types import MethodType

@contextmanager
def fp32_activations(model):
    import torch
    embedding=model.model.embed_tokens;original_embedding=embedding.forward
    linears=[module for module in model.modules() if isinstance(module,torch.nn.Linear)]
    originals=[module.forward for module in linears]
    def embed(module,*args,**kwargs):return original_embedding(*args,**kwargs).float()
    def linear(module,x):
        return torch.nn.functional.linear(x.float(),module.weight.float(),None if module.bias is None else module.bias.float())
    try:
        embedding.forward=MethodType(embed,embedding)
        for module in linears:module.forward=MethodType(linear,module)
        yield model
    finally:
        embedding.forward=original_embedding
        for module,original in zip(linears,originals):module.forward=original
