"""Verification checks for a LoRA fine-tune -> merge -> 4-bit pipeline.

The question these checks answer: did training actually change the model, was the adapter merged at the
right scale, and what does 4-bit cost? A falling training loss answers none of these.

References:
  - LoRA merge rule W' = W + (alpha / r) * B @ A: Hu et al., "LoRA" (2021), section 4.1.
  - Cluster bootstrap (resample whole groups, here schemas, not rows): Cameron, Gelbach and Miller,
    "Bootstrap-Based Improvements for Inference with Clustered Errors" (2008).
  - KL divergence between next-token distributions as a quantisation-damage measure: used in the
    llama.cpp perplexity/KL tooling and in Dettmers and Zettlemoyer, "The case for 4-bit precision" (2022).

Design rules: no silent fallbacks (anything unexpected raises or is reported, never skipped), and every
decoding setting that matters is pinned explicitly (the base model's generation_config samples with
temperature 0.7 and repetition_penalty 1.1, which would corrupt a JSON evaluation).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ADAPTER_KEY = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_([AB])(?:\.default)?\.weight$")
ModuleKey = Tuple[int, str, str]  # (layer, block, projection)


# ---------------------------------------------------------------- adapter and weights

def weight_name(key: ModuleKey) -> str:
    """Name of the base weight a LoRA module adapts (Qwen2/Llama layout)."""
    layer, block, proj = key
    return f"model.layers.{layer}.{block}.{proj}.weight"


def group_adapter(tensors: Dict[str, torch.Tensor]) -> Dict[ModuleKey, Tuple[torch.Tensor, torch.Tensor]]:
    """Group lora_A / lora_B tensors by module. Raises on any key it does not understand or any unpaired module."""
    parts: Dict[ModuleKey, Dict[str, torch.Tensor]] = {}
    for name, t in tensors.items():
        m = ADAPTER_KEY.search(name)
        if m is None:
            raise ValueError(f"unrecognised adapter tensor name: {name}")
        parts.setdefault((int(m.group(1)), m.group(2), m.group(3)), {})[m.group(4)] = t
    out = {}
    for key, ab in parts.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"module {key} has {sorted(ab)} but needs both A and B")
        out[key] = (ab["A"], ab["B"])
    if not out:
        raise ValueError("adapter has no LoRA tensors")
    return out


def adapter_scale(config: Dict[str, Any]) -> float:
    """The merge scale implied by an adapter_config.json: alpha/r, or alpha/sqrt(r) for rsLoRA."""
    r, alpha = config["r"], config["lora_alpha"]
    return alpha / (r ** 0.5) if config.get("use_rslora") else alpha / r


def check_weights(base_sd: Dict[str, torch.Tensor], merged_sd: Dict[str, torch.Tensor],
                  modules: Dict[ModuleKey, Tuple[torch.Tensor, torch.Tensor]], scale: float,
                  rounding_factor: float = 2.0, abs_slack: float = 1e-5,
                  legacy_tol: float = 0.05) -> Dict[str, Any]:
    """Check that merged == base + scale * B @ A on every adapted module and merged == base everywhere else.

    err    = ||merged - (base + scale*B@A)|| / ||scale*B@A||        (how far the merge is from the exact sum)
    floor  = ||fp16(exact) - exact|| / ||scale*B@A||                (the error that merely STORING the exact sum in
                                                                     the merged dtype costs; unavoidable)
    A module matches when err <= rounding_factor * floor + abs_slack. The factor 2 is a triangle-inequality bound,
    not a tuned number: a merge that rounds the update to fp16 and then rounds the sum again makes two roundings
    of similar size. A wrong scale, an unmerged adapter or the base relabeled as merged give err of 0.5 to 1.0,
    an order of magnitude above the floor.

    REVISION NOTE: the first version used a fixed absolute tolerance of 0.05, chosen before measuring. On the real
    merge (adapter change about 1% of the weights) fp16 rounding alone gave up to 0.055, so that version failed a
    correct merge. The fixed-tolerance result is still reported as n_match_legacy_tol for the record.
    """
    names = {weight_name(k) for k in modules}
    missing = sorted(n for n in names if n not in base_sd or n not in merged_sd)
    if missing:
        raise KeyError(f"adapted weights missing from base or merged state dict: {missing[:5]}")
    rel_change, err, floor = [], [], []
    for key, (A, B) in modules.items():
        n = weight_name(key)
        wb, wm = base_sd[n].float(), merged_sd[n]
        expected = scale * (B.float() @ A.float())
        exact = wb + expected
        en = expected.norm().clamp_min(1e-12)
        rel_change.append(((wm.float() - wb).norm() / wb.norm()).item())
        err.append(((wm.float() - exact).norm() / en).item())
        floor.append(((exact.to(wm.dtype).float() - exact).norm() / en).item())
    others = [n for n in base_sd if n not in names]
    only_base = sorted(set(base_sd) - set(merged_sd))
    only_merged = sorted(set(merged_sd) - set(base_sd))
    identical = sum(1 for n in others if n in merged_sd and torch.equal(base_sd[n], merged_sd[n]))
    rc, er, fl = np.array(rel_change), np.array(err), np.array(floor)
    ratio = er / np.maximum(fl, 1e-12)
    report = {
        "n_adapted": len(modules), "n_changed": int((rc > 0).sum()),
        "n_match_expected": int((er <= rounding_factor * fl + abs_slack).sum()),
        "n_match_legacy_tol": int((er <= legacy_tol).sum()), "legacy_tol": legacy_tol,
        "median_rel_change": float(np.median(rc)), "max_rel_change": float(rc.max()),
        "median_err": float(np.median(er)), "max_err": float(er.max()),
        "median_floor": float(np.median(fl)), "max_floor": float(fl.max()),
        "median_err_over_floor": float(np.median(ratio)), "max_err_over_floor": float(ratio.max()),
        "rounding_factor": rounding_factor, "abs_slack": abs_slack, "scale": scale,
        "n_other": len(others), "n_other_identical": identical,
        "only_in_base": only_base[:5], "only_in_merged": only_merged[:5],
    }
    report["passed"] = (report["n_changed"] == len(modules) and report["n_match_expected"] == len(modules)
                        and identical == len(others) and not only_base and not only_merged)
    return report


@torch.no_grad()
def set_adapter_scale(model: torch.nn.Module, base_sd: Dict[str, torch.Tensor],
                      modules: Dict[ModuleKey, Tuple[torch.Tensor, torch.Tensor]], scale: float) -> None:
    """Set every adapted weight to base + scale*B@A in place. scale 0 is exactly the base model."""
    params = dict(model.named_parameters())
    for key, (A, B) in modules.items():
        n = weight_name(key)
        p = params[n]
        delta = scale * (B.to(p.device).float() @ A.to(p.device).float())
        p.copy_((base_sd[n].to(p.device).float() + delta).to(p.dtype))


# ---------------------------------------------------------------- data

def parse_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Split a chat row into messages, schema (dict and canonical string) and gold output (dict)."""
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError(f"unexpected roles: {[m['role'] for m in msgs]}")
    user = msgs[1]["content"]
    m = re.match(r"Schema:\n(.*?)\n\nText:\n", user, re.S)
    if m is None:
        raise ValueError("user message does not start with 'Schema:' ... 'Text:'")
    schema = json.loads(m.group(1))
    return {"messages": msgs, "schema": schema, "schema_key": json.dumps(schema, sort_keys=True),
            "gold": json.loads(msgs[2]["content"])}


@dataclass
class Example:
    """Token ids of one chat. ids[resp_start:content_end] are the JSON tokens, ids[content_end] is <|im_end|>."""
    ids: List[int]
    resp_start: int
    content_end: int


def _ids(out: Any) -> List[int]:
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if len(out) and isinstance(out[0], list):
        out = out[0]
    return list(out)


def build_example(tok: Any, messages: Sequence[Dict[str, str]]) -> Example:
    """Tokenise a chat exactly as training did, and locate the JSON tokens. Raises if the boundaries are not clean."""
    if messages[-1]["role"] != "assistant":
        raise ValueError("last message must be the assistant answer")
    full = _ids(tok.apply_chat_template(list(messages), tokenize=True))
    prompt = _ids(tok.apply_chat_template(list(messages[:-1]), tokenize=True, add_generation_prompt=True))
    if full[:len(prompt)] != prompt:
        raise ValueError("prompt tokens are not a prefix of the full chat tokens")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if full[-2] != im_end:
        raise ValueError("expected <|im_end|> as second to last token")
    ex = Example(full, len(prompt), len(full) - 2)
    if ex.content_end - ex.resp_start < 1:
        raise ValueError("empty answer")
    return ex


# ---------------------------------------------------------------- teacher-forced scoring

@torch.no_grad()
def _batch_logprobs(model: torch.nn.Module, exs: Sequence[Example], pad_id: int, device: str) -> List[torch.Tensor]:
    """Per example: log-probs (n, vocab) for predicting the n answer tokens (JSON tokens then <|im_end|>)."""
    width = max(len(e.ids) for e in exs)
    ids = torch.full((len(exs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(exs), width), dtype=torch.long)
    for i, e in enumerate(exs):
        ids[i, :len(e.ids)] = torch.tensor(e.ids)
        mask[i, :len(e.ids)] = 1
    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
    return [logits[i, e.resp_start - 1:e.content_end].float().log_softmax(-1) for i, e in enumerate(exs)]


def score_models(models: Dict[str, torch.nn.Module], examples: Sequence[Example], pad_id: int, device: str,
                 batch_size: int = 4, pairs: Sequence[Tuple[str, str]] = ()) -> Dict[str, Dict[str, np.ndarray]]:
    """Teacher-forced scores per example, for every model, on the JSON tokens only (structure tokens excluded).

    nll:      mean negative log-likelihood of the JSON tokens.
    stop_lp:  log-probability of <|im_end|> right after the JSON (does the model learn to stop).
    kl[a->b]: mean KL(p_a || p_b) over JSON positions.  top1[a->b]: share of positions with the same argmax.
    """
    n = len(examples)
    out: Dict[str, Dict[str, np.ndarray]] = {"nll": {k: np.zeros(n) for k in models},
                                              "stop_lp": {k: np.zeros(n) for k in models},
                                              "kl": {f"{a}->{b}": np.zeros(n) for a, b in pairs},
                                              "top1": {f"{a}->{b}": np.zeros(n) for a, b in pairs}}
    for s in range(0, n, batch_size):
        exs = list(examples[s:s + batch_size])
        lps = {name: _batch_logprobs(m, exs, pad_id, device) for name, m in models.items()}
        for i, e in enumerate(exs):
            tgt = torch.tensor(e.ids[e.resp_start:e.content_end + 1])
            for name in models:
                lp = lps[name][i].cpu()
                tok_lp = lp.gather(1, tgt[:, None]).squeeze(1)
                out["nll"][name][s + i] = -tok_lp[:-1].mean().item()
                out["stop_lp"][name][s + i] = tok_lp[-1].item()
            for a, b in pairs:
                la, lb = lps[a][i].cpu()[:-1], lps[b][i].cpu()[:-1]
                out["kl"][f"{a}->{b}"][s + i] = (la.exp() * (la - lb)).sum(-1).mean().item()
                out["top1"][f"{a}->{b}"][s + i] = (la.argmax(-1) == lb.argmax(-1)).float().mean().item()
    return out


# ---------------------------------------------------------------- generation and JSON scoring

GEN_KWARGS = dict(do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)


@torch.no_grad()
def generate_json(model: torch.nn.Module, tok: Any, messages_list: Sequence[Sequence[Dict[str, str]]], device: str,
                  batch_size: int = 8, max_new_tokens: int = 400) -> List[Dict[str, Any]]:
    """Greedy generation with every decoding setting pinned (the model's own generation_config is NOT trusted)."""
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id
    tok.padding_side = "left"
    results = []
    for s in range(0, len(messages_list), batch_size):
        texts = [tok.apply_chat_template(list(m[:2]), tokenize=False, add_generation_prompt=True)
                 for m in messages_list[s:s + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=im_end, pad_token_id=pad_id,
                             **GEN_KWARGS)[:, enc["input_ids"].shape[1]:]
        for row in gen.tolist():
            stopped = im_end in row
            cut = row[:row.index(im_end)] if stopped else row
            results.append({"text": tok.decode(cut, skip_special_tokens=True), "stopped": stopped})
    return results


_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?(Z|[+-]\d{2}:?\d{2})?$")


def conforms(value: Any, spec: Any) -> bool:
    """Does a JSON value fit a schema spec such as "string|null", "number", "ISO date|null", "a|b|c", ["string"]?"""
    if isinstance(spec, dict):
        return isinstance(value, dict) and set(value) == set(spec) and all(conforms(value[k], spec[k]) for k in spec)
    if isinstance(spec, list):
        return isinstance(value, list) and all(conforms(v, spec[0]) for v in value)
    for alt in str(spec).split("|"):
        alt = alt.strip()
        if alt == "null" and value is None:
            return True
        if alt == "string" and isinstance(value, str):
            return True
        if alt == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if alt == "boolean" and isinstance(value, bool):
            return True
        if alt in ("ISO date", "ISO datetime") and isinstance(value, str) and _DATE.match(value):
            return True
        if alt not in ("null", "string", "number", "boolean", "ISO date", "ISO datetime") and value == alt:
            return True  # enum literal
    return False


def score_output(text: str, gold: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, float]:
    """valid JSON object; right keys; right types; exact match with gold; share of gold fields reproduced."""
    zero = {"valid": 0.0, "keys_ok": 0.0, "types_ok": 0.0, "exact": 0.0, "field_acc": 0.0}
    try:
        pred = json.loads(text)
    except json.JSONDecodeError:
        return zero
    if not isinstance(pred, dict):
        return zero
    keys_ok = set(pred) == set(schema)
    return {"valid": 1.0, "keys_ok": float(keys_ok), "types_ok": float(keys_ok and conforms(pred, schema)),
            "exact": float(pred == gold), "field_acc": sum(pred.get(k) == v for k, v in gold.items()) / len(gold)}


# ---------------------------------------------------------------- statistics and verdict

def cluster_bootstrap(values: np.ndarray, groups: Sequence[Any], n_boot: int = 2000,
                      seed: int = 1234) -> Tuple[float, float, float]:
    """Mean with a 95% interval from resampling whole groups (schemas), not rows."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    ids = np.unique(groups)
    sums = np.array([values[groups == g].sum() for g in ids])
    cnts = np.array([(groups == g).sum() for g in ids])
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(ids), size=(n_boot, len(ids)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def trained_verdict(weights: Optional[Dict[str, Any]], nll_base: np.ndarray, nll_cand: np.ndarray,
                    groups: Sequence[Any], min_rel_improvement: float = 0.10) -> Dict[str, Any]:
    """Decision rule: is the candidate a really trained model relative to the base?

    Passes only if (1) the weights check passes (when given), (2) JSON-token loss improves by at least
    min_rel_improvement, and (3) the 95% schema-cluster interval of the improvement excludes zero.
    """
    diff = np.asarray(nll_base) - np.asarray(nll_cand)
    mean, lo, hi = cluster_bootstrap(diff, groups)
    rel = mean / float(np.mean(nll_base))
    reasons = []
    if weights is not None and not weights["passed"]:
        reasons.append(f"weights check failed (changed {weights['n_changed']}/{weights['n_adapted']}, "
                       f"match {weights['n_match_expected']}/{weights['n_adapted']}, max_err {weights['max_err']:.3f}, "
                       f"max err/floor {weights['max_err_over_floor']:.1f})")
    if rel < min_rel_improvement:
        reasons.append(f"loss improved {rel:.1%}, below the {min_rel_improvement:.0%} bar")
    if lo <= 0:
        reasons.append(f"improvement interval [{lo:.4f}, {hi:.4f}] includes zero")
    return {"passed": not reasons, "rel_improvement": rel, "improvement_ci": (lo, hi), "reasons": reasons}
