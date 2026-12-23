# lora-check

After a LoRA fine-tune, an adapter merge and 4-bit quantization, how do you know you have a trained
model? A falling training loss does not answer that. This repo checks it directly.

Status: work in progress. Training and merging are done and recorded. Verification results are not
committed yet.

## The pipeline under test

| | |
|---|---|
| Task | Messy text to JSON that follows a given schema |
| Base model | Qwen2.5-1.5B-Instruct, pinned to revision `989aa798` |
| Data | `suneeldk/text-json`: 2,000 rows, 53 schemas |
| Split | By schema: 45 schemas (1,733 rows) to train, 8 unseen schemas (267 rows) to test |
| Training | fp16 LoRA, rank 16, alpha 32, 3 epochs, 327 steps, about 15 minutes on a Colab T4 |
| Outputs | Merged fp16 model (3.09 GB) and a 4-bit NF4 copy (1.14 GB) |

The split is by schema because rows that share a schema are not independent. A row-level split would
test formats the model had already seen.

## What the verification checks

- **Weights:** each of the 196 adapted matrices equals `base + (alpha / r) * B @ A`, within the error
  that storing the result in fp16 causes, and every other weight is unchanged.
- **Loss:** negative log-likelihood on the JSON tokens only, for unseen schemas, with a 95% interval
  from resampling whole schemas.
- **Behaviour:** greedy generation with decoding settings pinned, scored for valid JSON, keys, types
  and exact match.
- **Broken controls:** an unmerged adapter and two wrong merge scales, which the checks should reject.

## Problems found so far

Some of these would pass without any error.

- The model's inherited `generation_config.json` samples (temperature 0.7) and penalises repetition,
  which works against JSON output. Evaluation has to override it.
- Soup's leakage check compares input text only, so a row-level split would still report 0% overlap.
- When given a local base path, Soup records the base revision as unknown.
- A fixed tolerance in the first version of the weight check rejected a correct merge, because fp16
  rounding alone exceeded it.
- Four rows of the dataset are not valid UTF-8.

Details are in [`notes/`](notes/), including [predictions made before the runs](notes/predictions.md)
and how they compared.

## Running it

Unit tests:

```
python -m pytest -q
```

The notebooks in [`notebooks/`](notebooks/) run in order, `01` to `05`, on Google Colab. `01` to `04`
use a T4 GPU. They read and write a `lora-check` folder in Google Drive, so run them with the same
account. `05` is only needed for results from the first verification run; `04` already includes the
revised weight check.

## Limits

One base model, one dataset, one training run and 8 test schemas. Results here say nothing about other
tasks or prompt formats.
