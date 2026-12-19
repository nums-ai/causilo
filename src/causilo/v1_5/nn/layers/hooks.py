"""Guard inference optimizations that change observable intermediate tensors."""

from torch import nn


def has_forward_hooks(*modules: nn.Module) -> bool:
    """Assume hooks are present if PyTorch's private registries are unavailable."""
    try:
        if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
            return True
        for module in modules:
            if module._forward_hooks or module._forward_pre_hooks:
                return True
    except AttributeError:
        return True
    return False
