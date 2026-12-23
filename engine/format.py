"""The engine's model file: magic, 11-number header, then tensors in a fixed order. Standard library only."""
import struct

HEADER = "<9i2f"
DTYPES = {"f32": 0, "bf16": 1}


def tensor_names(layers, tied):
    names = ["model.embed_tokens.weight"]
    for i in range(layers):
        p = f"model.layers.{i}."
        names += [p + n + ".weight" for n in (
            "input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    names.append("model.norm.weight")
    if not tied:
        names.append("lm_head.weight")
    return names


def header(cfg, dtype):
    return b"BPRF" + struct.pack(HEADER, cfg["vocab"], cfg["hidden"], cfg["inter"], cfg["layers"], cfg["heads"],
                                 cfg["kv_heads"], cfg["head_dim"], int(cfg["tied"]), DTYPES[dtype],
                                 cfg["rope_theta"], cfg["rms_eps"])
