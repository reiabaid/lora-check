# Model and dataset choices (draft for the report)

Skill taught: structured extraction (messy text -> fixed JSON schema).

## Model comparison

| | Qwen2.5-1.5B-Instruct | Llama-3.2-1B-Instruct | Qwen2.5-3B-Instruct |
|---|---|---|---|
| License | Apache 2.0 (search-confirmed for the Qwen2.5 family) | Llama 3.2 Community License; gated, needs HF acceptance | NOT confirmed. I recall a non-Apache Qwen research license for 3B. Verify on the model card. |
| fp16 weights | ~2.9 GB (see membudget.py) | ~2.3 GB (unverified, from memory) | ~5.7 GB (unverified) |
| LoRA headroom on T4 (15 GB usable) | large: estimate ~9 GB at batch 4, seq 512 | larger | tight: logits + activations will dominate |
| Template | ChatML (`<|im_start|>`, `<|im_end|>`) | Llama-3 header tokens | ChatML |
| 4-bit | bitsandbytes NF4 supported in Soup (`quantization: 4bit`, `soup merge --save-format 4bit`) | same | same |

Not found by search: any T4 benchmark for these models. Headroom is inferred from my own estimator, not measured.

## Recommendation: Qwen2.5-1.5B-Instruct

Fits a T4 with room for logits (151,936-token vocab) and activations, so it can be trained in fp16 LoRA
without QLoRA. Apache-2.0 licence, and it is the task's own example, which keeps the comparison to
reviewers' expectations simple. Its tokenizer and ChatML template are widely used, which makes a template
mismatch easier to spot.

## Dataset: suneeldk/text-json (HuggingFace)

Verified from the card: 2,000 examples, Apache 2.0, English, 53 unique schemas (~38 examples each).
NOT stated on the card: generation method, split, column layout (only a `text` field is shown),
limitations. Treat as unknown until inspected in Colab.

Justification draft: it matches the target skill exactly (text + schema -> JSON), sits inside the 1-2k
size range, and is permissively licensed. Its weaknesses (undocumented provenance, only 53 schemas, many
near-identical examples per schema) are exactly why we hold out whole schemas, not random rows.

## Consequences for the design

- Unit of independence is the SCHEMA. Examples sharing a schema are not independent samples
  (same idea as nested instances sharing a map). Split by schema; report any metric with a
  bootstrap over schemas, not over rows.
- Soup's `data.val_split` splits by row; do not rely on it for the held-out set.
- Train fp16 LoRA (`quantization: none`), not QLoRA: merging an adapter trained against a 4-bit
  base into a different-precision base is a known silent-quality risk. It is on the silent-failure list.
- Soup version 0.78.0 (Nov 18, 2026) per PyPI; Python 3.11-3.13 required. Record the installed version.
