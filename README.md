# lora-check

Tools for checking whether a LoRA fine-tune -> merge -> 4-bit quantization pipeline
actually produced a trained model, instead of trusting a falling loss.

Status: work in progress. Currently contains a memory-budget estimator
(`src/lora_check/membudget.py`) whose assumptions are explicit parameters so that
estimate-vs-measured gaps can be explained.

```
python -m pytest -q
```
