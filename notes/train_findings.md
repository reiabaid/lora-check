# Training run findings (for the report)

Source: executed 02_train notebook, Colab T4, run id run_20261120_172458_891c2e86, soup-cli 0.78.0,
peft 0.21.2, torch 2.14.1+cu130, transformers 5.22.1. Logs in Drive: lora-check/train_run1/logs.

## What happened
- Two attempts failed before any training, both loudly:
  1. `soup train` exited 3: it needs `--yes` because Colab has no TTY for the confirmation prompt.
  2. peft refused to load with Colab's preinstalled torchao 0.10.0. Soup's message said to uninstall it.
     Uninstalled; before and after versions are in logs 04 and 06.
- Third attempt trained: 327 steps (3 epochs, effective batch 16), 15 minutes, 2.6 s/it.
- Soup's loss line: 0.3141 -> 0.0367 (first logged to last). Final grad norm 0.2333.
- Base revision recorded by Soup: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306.

## Facts that match the estimator
- Total params 1,562,179,072 and trainable 18,464,768 (1.18%) match membudget.py exactly
  (1.5437 B base + 18.46 M LoRA). This also shows r=16 and all 7 target modules were applied.

## Adapter check (cell 7)
- 196 lora_A and 196 lora_B tensors (28 layers x 7 modules). No lora_B matrix is exactly zero.
- Norms: A min 2.32 / median 2.36 / max 2.54. B min 0.10 / median 0.31 / max 1.01.
- Caveat: the check read `sorted(files)[-1]`, which is checkpoint-327, not the root adapter file.
  Confirm the two files are identical before relying on this. Non-zero B shows the adapter moved,
  not that the merged model behaves differently.

## Memory: three different numbers for the same run
| Source | Value | What it measures |
|---|---|---|
| My committed prediction | 8 GB | nvidia-smi peak |
| membudget.py (batch 2, length 512) | 6.39 GiB | tensors only |
| Soup "GPU peak" panel | 7.6 GiB | torch.cuda.max_memory_allocated / 1024^3 (callback.py) |
| nvidia-smi, 1 s samples | 13313 MiB (13.0 GiB) at 17:40:33 | everything the process holds, incl. allocator cache and CUDA context |
- Memory timeline (max per minute, MiB): 10061 at 17:25, 11347 at 17:26, 13313 from 17:27 to 17:40, flat.
  So it was NOT an end-of-run spike. The "17:40:33" in cell 6 was a bug of mine: max() on ties picked
  the last timestamp. The plateau at 13313 MiB is the PyTorch caching allocator keeping what it reserved.
  Reserved minus allocated is about 5.4 GiB (13.0 GiB reserved vs 7.6 GiB allocated), plus CUDA context.
- Estimator is about 1.2 GiB below Soup's allocated peak even at padded length 512. Causes not yet identified.
- Base dtype: the failed torchao attempt had loaded the weights onto the GPU, and the 17:23 sample reads
  3105 MiB. 1.56 B params at 2 bytes is about 2.9 GiB, so the base was stored in 16 bits (fp32 would be
  about 5.8 GiB). Indirect evidence, not a logged dtype.
- Root adapter file equals checkpoint-327 tensor for tensor, so the cell 7 norm check is valid.
  Adapter tensors are float32. adapter_config confirms r=16, alpha=32, dropout 0.05, all 7 target modules.

## Silent-change candidates seen in the log
- transformers printed that the model and generation config were updated to match the tokenizer
  (pad_token_id 151643). Check that eos_token_id still stops generation at `<|im_end|>` after merge.

## Output folder and run record (from the follow-up cell)
- adapter_model.safetensors is 73,911,112 bytes = 18,464,768 fp32 params x 4 bytes (73,859,072) plus header.
- Folder also holds adapter_config.json, tokenizer files, chat_template.jinja, training_args.bin, soup_run.json,
  rewind.jsonl and checkpoints 200, 300, 327. There is no merged model and no generation_config.json here.
- `soup runs show`: Revision 989aa798... (identity hub_commit), Commit: unknown, State: unknown. Soup could not
  record a code commit in Colab, so provenance rests on pip freeze, the config copy, the base revision and data hashes.
  It does not print the load dtype either.
- Loss curve (Soup's plot): about 0.31 at step 5, about 0.10 by step 60, then 0.05 to 0.10 until about step 220,
  then below 0.05 in epoch 3. The late drop after the epoch boundary (steps 109 and 218) is the pattern repeated
  data produces, so training loss alone cannot separate learning from memorising. Held-out loss decides.
- Cell 6 peak-time bug fixed in the repo notebook (first time at the peak, not the last).
