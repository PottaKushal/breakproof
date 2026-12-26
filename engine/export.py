"""Write a Hugging Face Qwen3 model (optionally with a LoRA adapter merged) as an engine file.

    python3 engine/export.py Qwen/Qwen3-1.7B model.bin [--adapter lora_adapter] [--tokens tokens.bin]

Needs torch and transformers, so it runs on Colab.
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import vocab
from format import header, tensor_names


def export(model, path):
    c = model.config
    theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
    cfg = {"vocab": c.vocab_size, "hidden": c.hidden_size, "inter": c.intermediate_size,
           "layers": c.num_hidden_layers, "heads": c.num_attention_heads, "kv_heads": c.num_key_value_heads,
           "head_dim": c.head_dim, "tied": c.tie_word_embeddings, "rope_theta": theta, "rms_eps": c.rms_norm_eps}
    weights = model.state_dict()
    # bfloat16 checkpoints are stored as they are; anything else becomes float32.
    dtype = "bf16" if weights["model.embed_tokens.weight"].dtype == torch.bfloat16 else "f32"
    with open(path, "wb") as f:
        f.write(header(cfg, dtype))
        for name in tensor_names(cfg["layers"], cfg["tied"]):
            t = weights[name].detach().cpu().contiguous()
            t = t.view(torch.int16) if dtype == "bf16" else t.float()
            f.write(t.numpy().tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--adapter", help="LoRA adapter directory to merge first")
    ap.add_argument("--tokens", help="also write the token bytes for --json-tools")
    args = ap.parse_args()
    if args.tokens:
        tok = AutoTokenizer.from_pretrained(args.model)
        vocab.write(args.tokens, vocab.from_tokenizer(json.loads(tok.backend_tokenizer.to_str())))
    # Merge in float32: an adapter's small changes would be rounded away in bfloat16.
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32 if args.adapter else "auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    export(model, args.out)


if __name__ == "__main__":
    main()
