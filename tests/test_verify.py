import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lora_check import verify as V  # noqa: E402
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception as e:  # tokenizer not cached and no network
        pytest.skip(f"tokenizer unavailable: {e}")


def tiny_model(seed: int) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).eval()


def make_adapter(model, r=4, seed=0):
    """A random adapter in PEFT's naming for every attention and mlp projection of the tiny model."""
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for i in range(2):
        for block, projs in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                             ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            for p in projs:
                w = dict(model.named_parameters())[f"model.layers.{i}.{block}.{p}.weight"]
                out_f, in_f = w.shape
                base = f"base_model.model.model.layers.{i}.{block}.{p}"
                tensors[f"{base}.lora_A.weight"] = torch.randn(r, in_f, generator=g) * 0.5
                tensors[f"{base}.lora_B.weight"] = torch.randn(out_f, r, generator=g) * 0.5
    return tensors


def merged_state(base_sd, modules, scale):
    sd = {k: v.clone() for k, v in base_sd.items()}
    for key, (A, B) in modules.items():
        n = V.weight_name(key)
        sd[n] = (base_sd[n].float() + scale * (B @ A)).to(base_sd[n].dtype)
    return sd


# ---------------- adapter parsing and the weights check

def test_group_adapter_pairs_all_modules():
    m = tiny_model(0)
    mods = V.group_adapter(make_adapter(m))
    assert len(mods) == 2 * 7


def test_group_adapter_rejects_unknown_key():
    with pytest.raises(ValueError):
        V.group_adapter({"something.else.weight": torch.zeros(1)})


def test_group_adapter_rejects_unpaired():
    t = make_adapter(tiny_model(0))
    del t[next(k for k in t if "lora_B" in k)]
    with pytest.raises(ValueError):
        V.group_adapter(t)


def test_adapter_scale():
    assert V.adapter_scale({"r": 16, "lora_alpha": 32}) == 2.0
    assert V.adapter_scale({"r": 64, "lora_alpha": 16}) == 0.25


def test_weights_check_passes_for_correct_merge():
    m = tiny_model(0)
    base = {k: v.detach().clone() for k, v in m.state_dict().items()}
    mods = V.group_adapter(make_adapter(m))
    rep = V.check_weights(base, merged_state(base, mods, 2.0), mods, 2.0)
    assert rep["passed"], rep
    assert rep["n_changed"] == rep["n_adapted"] == 14 and rep["n_other_identical"] == rep["n_other"]


@pytest.mark.parametrize("merged_scale", [0.0, 0.25, 1.0])
def test_weights_check_fails_for_wrong_scale_or_unmerged(merged_scale):
    m = tiny_model(0)
    base = {k: v.detach().clone() for k, v in m.state_dict().items()}
    mods = V.group_adapter(make_adapter(m))
    rep = V.check_weights(base, merged_state(base, mods, merged_scale), mods, 2.0)
    assert not rep["passed"]
    assert rep["max_err"] > 0.4


def fp16_case(rel_change: float, style: str, merge_scale: float = 2.0, seed: int = 0):
    """An fp16 base whose adapter update is about rel_change of the weights (the real run had about 0.8%),
    merged in fp16 either as fp16(exact sum) or the way peft does it (round the update, then add in fp16)."""
    m = tiny_model(seed)
    base = {k: v.detach().clone().half() for k, v in m.state_dict().items()}
    mods = V.group_adapter(make_adapter(m, seed=seed + 1))
    mods = {k: (A, B * (rel_change * base[V.weight_name(k)].float().norm() / (2.0 * (B @ A).norm()))) for k, (A, B) in mods.items()}
    merged = dict(base)
    for key, (A, B) in mods.items():
        n = V.weight_name(key)
        delta = merge_scale * (B @ A)
        merged[n] = ((base[n].float() + delta).half() if style == "exact"
                     else base[n] + delta.half())
    return base, merged, mods


@pytest.mark.parametrize("style", ["exact", "double_rounding"])
def test_weights_check_passes_fp16_merge_where_the_fixed_tolerance_failed(style):
    """Regression for the real run: update of about 0.3% of the weights, merged in fp16. Rounding alone puts
    err above the old fixed 0.05, but the merge is correct and the derived floor must accept it."""
    base, merged, mods = fp16_case(0.003, style)
    rep = V.check_weights(base, merged, mods, 2.0)
    assert rep["n_match_legacy_tol"] < rep["n_adapted"], "the old fixed tolerance should have failed here"
    assert rep["passed"], rep
    assert rep["max_err_over_floor"] <= 2.0


@pytest.mark.parametrize("merge_scale", [0.0, 0.25, 1.0])
def test_weights_check_still_fails_wrong_scales_in_fp16(merge_scale):
    base, merged, mods = fp16_case(0.003, "exact", merge_scale=merge_scale)
    rep = V.check_weights(base, merged, mods, 2.0)
    assert not rep["passed"] and rep["median_err_over_floor"] > 5


def test_weights_check_fails_when_base_is_relabeled_as_merged():
    m = tiny_model(0)
    base = {k: v.detach().clone() for k, v in m.state_dict().items()}
    mods = V.group_adapter(make_adapter(m))
    rep = V.check_weights(base, base, mods, 2.0)
    assert rep["n_changed"] == 0 and not rep["passed"]


def test_weights_check_fails_when_an_unadapted_tensor_changes():
    m = tiny_model(0)
    base = {k: v.detach().clone() for k, v in m.state_dict().items()}
    mods = V.group_adapter(make_adapter(m))
    merged = merged_state(base, mods, 2.0)
    merged["model.norm.weight"] = merged["model.norm.weight"] + 1.0
    assert not V.check_weights(base, merged, mods, 2.0)["passed"]


def test_set_adapter_scale_zero_is_exactly_base_and_two_matches_merge():
    m = tiny_model(0)
    base = {k: v.detach().clone() for k, v in m.state_dict().items()}
    mods = V.group_adapter(make_adapter(m))
    V.set_adapter_scale(m, base, mods, 2.0)
    expect = merged_state(base, mods, 2.0)
    assert all(torch.allclose(m.state_dict()[k], expect[k], atol=1e-6) for k in expect)
    V.set_adapter_scale(m, base, mods, 0.0)
    assert all(torch.equal(m.state_dict()[k], base[k]) for k in base)


# ---------------- data boundaries (real tokenizer)

def _row(schema, text, answer):
    return {"messages": [
        {"role": "system", "content": "You extract information from text into JSON that follows the given schema. Output only JSON."},
        {"role": "user", "content": f"Schema:\n{json.dumps(schema)}\n\nText:\n{text}"},
        {"role": "assistant", "content": json.dumps(answer)}]}


def test_build_example_boundaries(tok):
    row = _row({"a": "string", "b": "number|null"}, "alpha 3", {"a": "alpha", "b": 3})
    p = V.parse_row(row)
    ex = V.build_example(tok, p["messages"])
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert ex.ids[ex.content_end] == im_end
    assert tok.decode(ex.ids[ex.resp_start:ex.content_end]) == json.dumps({"a": "alpha", "b": 3})
    assert tok.decode(ex.ids[:ex.resp_start]).endswith("<|im_start|>assistant\n")


def test_parse_row_rejects_wrong_layout():
    with pytest.raises(ValueError):
        V.parse_row({"messages": [{"role": "user", "content": "x"}]})


# ---------------- scoring on a tiny model

def test_score_models_identical_models_have_zero_kl_and_full_agreement(tok):
    m = tiny_model(1)
    rows = [V.parse_row(_row({"a": "string"}, f"text {i}", {"a": f"v{i}"})) for i in range(5)]
    exs = [V.build_example(tok, r["messages"]) for r in rows]
    res = V.score_models({"x": m, "y": m}, exs, tok.pad_token_id, "cpu", batch_size=2, pairs=[("x", "y")])
    assert np.isfinite(res["nll"]["x"]).all() and (res["nll"]["x"] > 0).all()
    assert np.allclose(res["kl"]["x->y"], 0, atol=1e-6) and np.allclose(res["top1"]["x->y"], 1.0)


def test_score_models_different_models_differ(tok):
    rows = [V.parse_row(_row({"a": "string"}, f"text {i}", {"a": f"v{i}"})) for i in range(3)]
    exs = [V.build_example(tok, r["messages"]) for r in rows]
    res = V.score_models({"x": tiny_model(1), "y": tiny_model(2)}, exs, tok.pad_token_id, "cpu",
                         batch_size=3, pairs=[("x", "y")])
    assert (res["kl"]["x->y"] > 0).all()


def test_batching_does_not_change_scores(tok):
    m = tiny_model(1)
    rows = [V.parse_row(_row({"a": "string"}, "t" * i, {"a": "v" * i})) for i in range(1, 6)]
    exs = [V.build_example(tok, r["messages"]) for r in rows]
    a = V.score_models({"m": m}, exs, tok.pad_token_id, "cpu", batch_size=1)["nll"]["m"]
    b = V.score_models({"m": m}, exs, tok.pad_token_id, "cpu", batch_size=5)["nll"]["m"]
    assert np.allclose(a, b, atol=1e-4)


def test_generate_json_returns_one_result_per_prompt(tok):
    rows = [V.parse_row(_row({"a": "string"}, f"text {i}", {"a": "v"})) for i in range(3)]
    res = V.generate_json(tiny_model(1), tok, [r["messages"] for r in rows], "cpu", batch_size=2, max_new_tokens=4)
    assert len(res) == 3 and all(set(r) == {"text", "stopped"} for r in res)


# ---------------- JSON scoring, statistics, verdict

SCHEMA = {"name": "string", "age": "number|null", "level": "low|high", "when": "ISO date|null", "tags": ["string"]}
GOLD = {"name": "Ann", "age": 3, "level": "low", "when": "2024-01-02", "tags": ["x"]}


def test_score_output_perfect_and_wrong():
    assert V.score_output(json.dumps(GOLD), GOLD, SCHEMA) == {
        "valid": 1.0, "keys_ok": 1.0, "types_ok": 1.0, "exact": 1.0, "field_acc": 1.0}
    bad_type = dict(GOLD, age="three")
    s = V.score_output(json.dumps(bad_type), GOLD, SCHEMA)
    assert s["valid"] == 1 and s["keys_ok"] == 1 and s["types_ok"] == 0 and s["exact"] == 0
    assert V.score_output("not json", GOLD, SCHEMA)["valid"] == 0
    assert V.score_output(json.dumps({"name": "Ann"}), GOLD, SCHEMA)["keys_ok"] == 0
    assert V.score_output(json.dumps([1]), GOLD, SCHEMA)["valid"] == 0


def test_conforms_enum_null_bool_number():
    assert V.conforms("low", "low|high") and not V.conforms("mid", "low|high")
    assert V.conforms(None, "string|null") and not V.conforms(None, "string")
    assert not V.conforms(True, "number")
    assert V.conforms("2024-01-02T10:00:00", "ISO datetime") and not V.conforms("tomorrow", "ISO date")


def test_cluster_bootstrap_constant_and_width():
    vals = np.ones(20)
    assert V.cluster_bootstrap(vals, np.repeat(np.arange(4), 5)) == (1.0, 1.0, 1.0)
    rng = np.random.RandomState(0)
    g = np.repeat(np.arange(8), 30)
    v = rng.randn(240) + np.repeat(rng.randn(8), 30)  # shared per-group shift
    _, lo, hi = V.cluster_bootstrap(v, g)
    row_boot = np.percentile([rng.choice(v, 240).mean() for _ in range(2000)], [2.5, 97.5])
    assert (hi - lo) > (row_boot[1] - row_boot[0])  # clustering must widen the interval


def test_trained_verdict_passes_real_improvement_and_fails_controls():
    g = np.repeat(np.arange(8), 10)
    base = np.full(80, 1.0) + np.random.RandomState(0).randn(80) * 0.01
    good = base * 0.5
    ok_w = {"passed": True, "n_changed": 14, "n_adapted": 14, "n_match_expected": 14, "max_err": 0.0, "max_err_over_floor": 1.0}
    bad_w = {"passed": False, "n_changed": 0, "n_adapted": 14, "n_match_expected": 0, "max_err": 1.0, "max_err_over_floor": 20.0}
    assert V.trained_verdict(ok_w, base, good, g)["passed"]
    relabeled = V.trained_verdict(bad_w, base, base.copy(), g)
    assert not relabeled["passed"] and len(relabeled["reasons"]) == 3
    assert not V.trained_verdict(None, base, base * 0.98, g)["passed"]  # tiny gain is not enough
