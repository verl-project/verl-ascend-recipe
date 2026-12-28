"""Select the model from the HF model type."""

from . import kimi_k3

_MODELS = {"kimi_k3": kimi_k3}


def get_model(name):
    if name not in _MODELS:
        raise ValueError(f"unsupported model_type={name}, expected one of {sorted(_MODELS)}")
    return _MODELS[name]
