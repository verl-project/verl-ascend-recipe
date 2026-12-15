"""Explicit input adapters. No implicit interpretation of unsupported model types."""
from dataclasses import asdict,replace
from .config import Model,Config,GIB

def from_hf_config(hf, *, moe_every=1, **overrides):
    """For standard decoder-only GQA/SwiGLU models with regular MoE cadence.

    Supply overrides for model-specific fields. This does not load model weights.
    """
    required={"layers":"num_hidden_layers","hidden":"hidden_size","heads":"num_attention_heads",
              "intermediate":"intermediate_size","vocab":"vocab_size"}
    result={k:hf[v] for k,v in required.items()}
    result.update(kv_heads=hf.get("num_key_value_heads",result["heads"]),
        experts=hf.get("num_experts",hf.get("num_local_experts",0)),
        expert_intermediate=hf.get("moe_intermediate_size",result["intermediate"]),
        top_k=hf.get("num_experts_per_tok",2),moe_every=moe_every,
        tied_embeddings=hf.get("tie_word_embeddings",False))
    result.update(overrides)
    return Model(**result)

def compare_measurement(result, *, allocated_bytes, reserved_bytes=None, device_bytes=None):
    """Compare measured peaks, without silently fitting across workloads."""
    peak=result["worst_rank"]
    predicted={"allocated":peak["peak_allocated_bytes"],"reserved":peak["peak_reserved_estimate_bytes"],
               "device":peak["peak_device_estimate_bytes"]}
    measured={"allocated":allocated_bytes,"reserved":reserved_bytes,"device":device_bytes}
    out={}
    for k,m in measured.items():
        if m is None: continue
        if m<=0: raise ValueError("measured peak must be positive")
        p=predicted[k]
        out[k]={"estimated_gib":p/GIB,"measured_gib":m/GIB,"signed_error_percent":100*(p-m)/m}
    return out
