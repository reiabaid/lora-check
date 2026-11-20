# Merge and 4-bit findings (for the report)

Source: executed 03_merge notebook, Colab T4, 2026-11-20 18:12 to 18:14 UTC. soup-cli 0.78.0.
Adapter: lora-check/train_run1/output (root file equals checkpoint-327). Base pinned to revision 989aa798...

## Artifacts
| Artifact | File | Bytes | sha256[:16] |
|---|---|---|---|
| merged fp16 | merged_fp16/model.safetensors | 3,087,466,808 | f3b5612c0fbbc5cd |
| merged 4-bit (bnb nf4) | merged_4bit/model.safetensors | 1,143,327,355 | 17020947061d19a1 |
- 4-bit config: nf4, double quant on, compute dtype float16, quant_method bitsandbytes.
- Soup's 4-bit path stages an fp16 merge, then reloads it with a bnb 4-bit config and saves. So the 4-bit model
  is the same merge, quantized once.

## Measured memory (1 s samples, per phase, above a baseline of GPU 0 MiB and host RAM 1336 MiB)
| Phase | Seconds | GPU peak | Host RAM peak |
|---|---|---|---|
| merge fp16 | 66.8 | 177 MiB | 5257 MiB (3921 above baseline) |
| 4-bit | 78.0 | 1293 MiB | 5209 MiB (3873 above baseline) |
- The fp16 merge ran on the CPU. My estimator and my committed prediction both assumed a GPU merge
  (2.97 GiB and 3.5 GB). That assumption was wrong. The GPU number is only a CUDA context.
- 4-bit GPU peak 1.26 GiB: close to the estimator (1.10 GiB) and my prediction (1.5 GB).
- Host RAM: estimator 5.85 GiB, prediction 7 GB, measured 3.8 to 3.9 GiB above baseline. The estimate assumed
  a second full copy of the weights during saving. The measurement does not show one.

## Predictions vs actual (Addendum A)
| Item | Predicted | Actual |
|---|---|---|
| merged fp16 size | about 3.1 GB | 3.09 GB |
| 4-bit size | about 1.2 GB | 1.14 GB |
| same base revision as training | yes | yes (pinned path), but see below |
| all 196 modules differ from base | yes | not checked yet |
| stops at <|im_end|> | yes | not checked yet |

## Silent-failure candidates from this phase
1. Soup's own record says "Base revision: unknown (legacy, local source or base override)" because the base was
   passed as a local path. Pinning the revision ourselves is what preserved provenance. Soup's record lost it.
2. generation_config.json (inherited from the base) has do_sample true, temperature 0.7, top_k 20, top_p 0.8 and
   repetition_penalty 1.1. Anything that generates with defaults is sampled and penalised for repeating tokens,
   which is hostile to JSON. All evaluation must pin greedy decoding and repetition_penalty 1.0 explicitly.
3. eos_token_id is [151645, 151643] in generation_config but only 151645 in config.json.
