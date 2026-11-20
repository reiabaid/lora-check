# Setup phase findings (for the report)

Source: final clean Colab run, 2026-11-20, Tesla T4 15360 MiB, Python 3.13.16, torch 2.14.1+cu130,
soup-cli 0.78.0, trl 0.29.1, bitsandbytes 0.50.2. Logs in Drive: lora-check/setup_final/logs.

## Data
- suneeldk/text-json: 2000 rows, one `text` column. 53 schemas (matches card).
- 4 rows (lines 11, 13, 21, 30) are not valid UTF-8. Bytes 0xa3, 0x80, 0x80, 0x92 decode in cp1252 to
  pound, euro, euro, right single quote. Only those bytes were repaired and each repair is logged
  (06a_repaired_bytes.json). All 2000 rows parsed.
- Split by schema (unit of independence): 45 train schemas / 1733 rows, 8 test schemas / 267 rows.
  Test schemas: weather, exams, payroll, events, lab results, product reviews, flights, performance reviews.
- Split files reproduce byte for byte on two machines (local Windows CPU run and Colab):
  train sha256[:16] 24cb03b0232c5c55, test sha256[:16] 7fde246fe50f4e47.
- Token lengths (train, Qwen template): min 122, median 174, p95 234, max 423. Nothing truncated at 512.

## Soup checks
- `soup data validate`: 1733/1733 valid (chatml). `inspect`: 0 duplicates, 0 empty.
- `soup data doctor`: overall MINOR. Only finding: template has no `{% generation %}` markers.
- `soup data leakage`: 0 of 267 eval rows matched (exact input text only; it cannot see shared schemas).
- `soup data lint`: exit 3. It only supports preference data. Failure kept in the first run's log
  (lora-check/logs/10_soup_lint.txt).

## What is in the loss (verified, not assumed)
Soup source (soup_cli/data/loss_mask.py, v0.78.0): without generation markers it uses an incremental
render fallback and the docstring says the role-prefix tokens end up in the loss too.
`data.train_on_responses_only` defaults to True.
I ran Soup's own `build_assistant_only_labels` locally on real rows with the Qwen tokenizer:
- Trained tokens: `<|im_start|>`, `assistant`, `\n`, the JSON, `<|im_end|>`, `\n`.
- System and user tokens: not trained. `<|im_end|>` IS trained, so the model can learn to stop.
- 5 structural tokens per row are trivially predictable = about 7.7% of loss tokens (mean 65 per row).
- Consequence for part 2: the reported loss is partly easy tokens. Measure held-out loss on JSON content
  tokens only, and say so. Caveat: this was Soup's function run locally, not captured from the training run.

## Predictions vs actual (predictions.md was not edited)
| Item | Predicted | Actual |
|---|---|---|
| Schemas | 53 | 53 |
| Median tokens | 220 | 174 |
| Share over 512 tokens | 2% | 0% (max 423) |
| Doctor verdict | OK or MINOR | MINOR (masking) |
| Exact-text leakage | none | 0 matched |
Memory consequence: batches pad to the longest example (about 250 to 423 tokens), not 512, so logits and
activations should come in below the 8 GB guess. Explain this in the estimate vs actual gap.

## Silent-failure candidates found so far
1. Wrong-encoding bytes in the source file (loud with the datasets library, silent with errors="replace").
2. Role-prefix tokens in the loss (doctor says MINOR; code confirms).
3. Set iteration order changed row order and file hashes between runs (my bug, fixed).
4. CRLF vs LF changed file hashes across operating systems (my bug, fixed).
5. Soup leakage check only compares input text, so a by-row split would still show 0%.
6. `soup data lint` does not apply to SFT data (exits 3, so loud, but easy to assume it ran).
