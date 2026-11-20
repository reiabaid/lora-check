import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lora_check.membudget import (  # noqa: E402
    ModelConfig, TrainConfig, base_params, lora_params, training_budget, export_budget,
)

# Qwen2.5-1.5B-Instruct config values (from memory; MUST be re-checked against the
# real config.json in Colab before the numbers go in the report).
QWEN15 = ModelConfig(hidden=1536, layers=28, heads=12, kv_heads=2,
                     intermediate=8960, vocab=151936, tied_embeddings=True)


def test_param_count_near_published_1_54b():
    assert base_params(QWEN15) == pytest.approx(1.54e9, rel=0.01)


def test_lora_params_hand_computed():
    # r=16, q only: 28 layers * 16 * (1536+1536)
    assert lora_params(QWEN15, 16, ("q",)) == 28 * 16 * 3072


def test_unknown_lora_target_raises():
    with pytest.raises(ValueError):
        lora_params(QWEN15, 16, ("bogus",))


def test_logits_scale_linearly_with_batch_and_seq():
    a = training_budget(QWEN15, TrainConfig(batch=1, seq=512, lora_r=16))["logits"]
    b = training_budget(QWEN15, TrainConfig(batch=4, seq=512, lora_r=16))["logits"]
    assert b == pytest.approx(4 * a)


def test_grad_checkpointing_reduces_activations():
    base = TrainConfig(batch=4, seq=1024, lora_r=16)
    ckpt = TrainConfig(batch=4, seq=1024, lora_r=16, grad_checkpointing=True)
    assert training_budget(QWEN15, ckpt)["activations"] < training_budget(QWEN15, base)["activations"]


def test_total_is_sum_of_parts():
    d = training_budget(QWEN15, TrainConfig(batch=2, seq=512, lora_r=16))
    total = d.pop("TOTAL_peak_estimate")
    assert total == pytest.approx(sum(d.values()))


def test_missing_config_field_raises():
    with pytest.raises(KeyError):
        ModelConfig.from_hf({"hidden_size": 8})


def test_export_quantize_gpu_smaller_than_fp16_weights():
    e = export_budget(QWEN15, TrainConfig(batch=1, seq=512, lora_r=16))
    assert e["quantize"]["gpu_gb"] < base_params(QWEN15) * 2 / 1024**3
