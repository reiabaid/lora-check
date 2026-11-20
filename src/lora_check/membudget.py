"""Back-of-envelope GPU/CPU memory budget for LoRA fine-tune -> merge -> 4-bit quantize.

Every number here is an ESTIMATE built from explicit assumptions, written down BEFORE
training so it can be compared with measured nvidia-smi peaks. Each assumption is a
named parameter, not a hidden constant, so the estimate-vs-actual gap can be explained
by pointing at the assumption that was wrong.

References for the formulas:
  - Activation memory per transformer layer: Korthikanti et al., "Reducing Activation
    Recomputation in Large Transformer Models" (2022), ~34*s*b*h bytes at 16-bit
    without recomputation (attention scores excluded: we assume fused SDPA kernels).
  - LoRA: Hu et al., 2021. Adapter params per target module = r * (d_in + d_out).
  - Adam keeps two fp32 states per trainable parameter (Kingma & Ba, 2014).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict

GB = 1024**3


@dataclass(frozen=True)
class ModelConfig:
    """Subset of a HuggingFace config.json needed for the estimate."""

    hidden: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    tied_embeddings: bool = True
    qkv_bias: bool = True  # Qwen2.5 uses bias on q/k/v projections

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @classmethod
    def from_hf(cls, cfg: Dict) -> "ModelConfig":
        """Build from a parsed config.json. Raises KeyError if a field is missing:
        no silent defaults, so a wrong model cannot be budgeted by accident."""
        return cls(
            hidden=cfg["hidden_size"],
            layers=cfg["num_hidden_layers"],
            heads=cfg["num_attention_heads"],
            kv_heads=cfg["num_key_value_heads"],
            intermediate=cfg["intermediate_size"],
            vocab=cfg["vocab_size"],
            tied_embeddings=cfg["tie_word_embeddings"],
        )


@dataclass(frozen=True)
class TrainConfig:
    batch: int
    seq: int
    lora_r: int
    weight_bytes: int = 2  # fp16 base weights (T4 has no bf16)
    grad_checkpointing: bool = False
    act_factor: float = 34.0  # bytes per (s*b*h) per layer, Korthikanti et al.
    # logits: fp16 logits + fp32 upcast + fp32 gradient of the loss wrt logits
    logits_bytes_per_elem: int = 2 + 4 + 4
    lora_targets: tuple = ("q", "k", "v", "o", "gate", "up", "down")
    adapter_bytes: int = 4  # adapter kept in fp32
    optimizer_states: int = 2  # Adam: m and v
    cuda_context_gb: float = 0.4  # CUDA context + cuBLAS workspaces, rough


def base_params(m: ModelConfig) -> int:
    """Total parameter count of a Qwen2/Llama-style decoder."""
    kv = m.kv_heads * m.head_dim
    attn = m.hidden * m.hidden * 2 + m.hidden * kv * 2  # q,o + k,v
    if m.qkv_bias:
        attn += m.hidden + 2 * kv
    mlp = 3 * m.hidden * m.intermediate
    norms = 2 * m.hidden
    per_layer = attn + mlp + norms
    embed = m.vocab * m.hidden
    head = 0 if m.tied_embeddings else embed
    return embed + head + m.layers * per_layer + m.hidden  # + final norm


def lora_params(m: ModelConfig, r: int, targets: tuple) -> int:
    """Adapter params = sum over target modules of r*(d_in+d_out) (Hu et al., 2021)."""
    kv = m.kv_heads * m.head_dim
    dims = {
        "q": (m.hidden, m.hidden),
        "k": (m.hidden, kv),
        "v": (m.hidden, kv),
        "o": (m.hidden, m.hidden),
        "gate": (m.hidden, m.intermediate),
        "up": (m.hidden, m.intermediate),
        "down": (m.intermediate, m.hidden),
    }
    unknown = set(targets) - set(dims)
    if unknown:
        raise ValueError(f"unknown LoRA targets: {unknown}")
    return m.layers * sum(r * (dims[t][0] + dims[t][1]) for t in targets)


def training_budget(m: ModelConfig, t: TrainConfig) -> Dict[str, float]:
    """Estimated peak GPU memory (GB) during LoRA training, by component."""
    weights = base_params(m) * t.weight_bytes
    n_lora = lora_params(m, t.lora_r, t.lora_targets)
    adapter = n_lora * t.adapter_bytes
    grads = n_lora * t.adapter_bytes  # only adapter gets gradients
    opt = n_lora * 4 * t.optimizer_states
    sbh = t.seq * t.batch * m.hidden
    if t.grad_checkpointing:
        # store layer inputs only, plus one layer fully materialised during recompute
        acts = (m.layers * sbh * t.weight_bytes) + sbh * t.act_factor
    else:
        acts = m.layers * sbh * t.act_factor
    logits = t.batch * t.seq * m.vocab * t.logits_bytes_per_elem
    parts = {
        "base_weights": weights,
        "adapter": adapter,
        "adapter_grads": grads,
        "optimizer_states": opt,
        "activations": acts,
        "logits": logits,
        "cuda_context": t.cuda_context_gb * GB,
    }
    out = {k: v / GB for k, v in parts.items()}
    out["TOTAL_peak_estimate"] = sum(out.values())
    return out


def export_budget(m: ModelConfig, t: TrainConfig, quant_bytes_per_param: float = 0.5625) -> Dict[str, Dict[str, float]]:
    """Estimated peaks for merge and 4-bit quantization (GB), split GPU vs host RAM.

    merge: fp16 base + fp32 adapter resident, plus one temporary delta matrix
           (largest module) per merged layer; save_pretrained may hold a second copy
           of the state dict while serialising (assumed worst case).
    quant: fp16 weights are loaded then quantized, so peak ~ fp16 copy + 4-bit copy.
           quant_bytes_per_param=0.5625 = 4 bit + per-block scales (NF4, block 64).
    """
    w16 = base_params(m) * 2
    n_lora = lora_params(m, t.lora_r, t.lora_targets)
    largest = max(m.hidden * m.intermediate, m.hidden * m.hidden) * 2
    merge_host = w16 + n_lora * 4 + largest + w16  # + serialisation copy
    merge_gpu = w16 + n_lora * 4 + largest
    q_host = w16
    q_gpu = base_params(m) * quant_bytes_per_param + w16 * 0.1  # transient shard on GPU
    return {
        "merge": {"gpu_gb": merge_gpu / GB, "host_ram_gb": merge_host / GB},
        "quantize": {"gpu_gb": q_gpu / GB, "host_ram_gb": q_host / GB},
    }


def _fmt(d: Dict[str, float]) -> str:
    return "\n".join(f"  {k:<22}{v:8.3f} GB" for k, v in d.items())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hf-config", required=True, help="path to the model's config.json")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--lora-r", type=int, required=True)
    p.add_argument("--grad-checkpointing", action="store_true")
    a = p.parse_args()
    with open(a.hf_config, encoding="utf-8") as f:
        m = ModelConfig.from_hf(json.load(f))
    t = TrainConfig(a.batch, a.seq, a.lora_r, grad_checkpointing=a.grad_checkpointing)
    print(f"base params: {base_params(m)/1e9:.3f} B   LoRA params: {lora_params(m, t.lora_r, t.lora_targets)/1e6:.2f} M")
    print("TRAINING (GPU):\n" + _fmt(training_budget(m, t)))
    for stage, d in export_budget(m, t).items():
        print(f"{stage.upper()}:\n" + _fmt(d))


if __name__ == "__main__":
    main()
