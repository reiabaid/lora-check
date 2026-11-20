# Predictions (write BEFORE running any Colab cell)

IMPORTANT DISCLOSURE: Claude drafted every answer below at Reia's request.
Reia must read each one, change anything she disagrees with, and then commit.
Memory numbers are NOT independent: Claude had already seen the estimator output
for batch 4, length 512 (about 9.2 GB) before writing them.

Rules:
1. Edit freely until you commit. After the commit, do not edit. Add dated lines instead.
2. Commit this file BEFORE you run cell 1. The commit time is your proof.

Written at (local time): ________
Reviewed and adopted by Reia: [ ] yes

## Memory (part 1)

Settings assumed: batch 2, max length 512, LoRA rank 16, all 7 linear layers, no gradient checkpointing, fp16.
Why: small batch keeps a 15 GB T4 safe, and 512 should cover most examples.

- Peak GPU memory during LoRA training (as nvidia-smi shows it): 8 GB
  Why: weights are 1.5B x 2 bytes = 3 GB. Logits (2 x 512 x 152k words x about 10 bytes) are about 1.5 GB.
  Activations are about 1.4 GB. That is about 6.4 GB on paper. nvidia-smi usually reads 1 to 2 GB higher
  because PyTorch keeps spare memory cached.
- Biggest part: the base weights, then logits and activations almost tied.
  Why: weights are fixed at 3 GB. The adapter and optimizer are tiny (under 0.3 GB) because LoRA trains few numbers.
- Peak GPU memory during merge: 3.5 GB
  Why: the model is loaded in fp16 (3 GB) plus a small temporary matrix and CUDA overhead.
- Peak CPU RAM during merge: 7 GB
  Why: saving can hold a second copy of the weights (3 GB + 3 GB) plus Python and library overhead.
- Peak GPU memory during 4-bit quantization: 1.5 GB
  Why: 4-bit weights are about a quarter of 3 GB (0.8 GB), plus loading shards and CUDA overhead.
- Estimator output, for reference only (made by Claude, not your guess).
  Run it AFTER you commit your numbers, then paste it here: ____

## Data

- Number of distinct schemas found: 53
  Why: the card says 53. Counting after sorting keys could differ if two schemas only differ in key order.
- Share of training examples longer than 512 tokens: 2%
  Why: each example is a short text, a short schema and a JSON answer, plus about 40 tokens of template.
- Median length: 220 tokens
  Why: schema about 60 tokens, text about 80, JSON answer about 40, template about 40.
- `soup data doctor`: OK or MINOR, no MAJOR.
  Why: I expect a small note about the default system prompt or masking, nothing that breaks training.
- `soup data leakage` overlap between train and test: none for exact texts, maybe a near duplicate warning.
  Why: cell 6 already asserts zero identical inputs, and the split is by schema.

## Training

- Final loss compared with first step: about 4 to 6 times lower (for example 1.2 down to 0.25).
  Why: the output format is very regular, so loss on JSON tokens drops fast, then flattens.
- Adapter B matrix after training: clearly nonzero.
  Why: LoRA starts B at exactly zero, so any learning has to move it away from zero.

## Verification (part 2)

- Valid JSON on held-out schemas: base 85%, merged 99%, 4-bit 98%.
  Why: Qwen 1.5B already writes JSON often but sometimes adds text or code fences. Training removes that habit.
- Right keys and types: base 55%, merged 90%, 4-bit 88%.
  Why: the base model invents or misses keys when it does not know the format. Held-out schemas are new, so I do not expect near 100%.
- Quality drop from merged to 4-bit: about 2 points.
  Why: small models lose a little under 4-bit, but this task is simple and structured.
- Fake models my checker will fail to catch: a merge with the wrong scale (too small), and a model that only memorized the format.
  Why: both still produce valid JSON, so a format-based check cannot tell them apart from a real model.
- Will `soup ship` pass a broken model? Yes, probably the wrong-scale merge.
  Why: it only checks a task win and small bundled suites. A weak but nonzero improvement could still pass.
  I expect it to correctly reject a model identical to the base.

---
## Addendum A: merge and 4-bit predictions (2026-11-20, before the merge run)

Edit anything you disagree with, then commit before running the merge notebook.
The earlier merge and quantization memory guesses above stay as they are.

- Merged fp16 folder size: about 3.1 GB.
  Why: 1.54 billion parameters at 2 bytes each.
- 4-bit folder size: about 1.2 GB.
  Why: most weights shrink to about a quarter, but the embedding table stays 16-bit (about 0.5 GB).
- Weights that change in the merge: all 196 adapted modules differ from the base.
  Why: every adapter matrix moved away from zero during training.
- The merged model stops at the end-of-turn token `<|im_end|>`.
  Why: that token was part of what the model trained on.
- The base used for the merge is the same version that was trained.
  Why: the notebook pins it and fails if it differs.
