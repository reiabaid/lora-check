"""Build notebooks/04_verify_cells.py (and the .ipynb) with src/lora_check/verify.py embedded, so the code that
runs in Colab is the exact file the tests cover.

Usage (from the repo root): python scripts/build_verify_notebook.py
"""
import subprocess
import sys

LIB = open("src/lora_check/verify.py", encoding="utf-8").read()
Q3 = "'" * 3
assert Q3 not in LIB, "library must not contain triple single quotes (it is embedded in a raw string)"

TEMPLATE = r'''# Part 2: verification of base vs merged vs 4-bit (Colab, T4). Run top to bottom. Failures raise.
# Needs: setup_final/data/test.jsonl, train_run1/output (adapter), merge_run1/merged_fp16 and merged_4bit in Drive.

# %% [cell 1] Setup, protocol record (device type is part of the protocol), artifact hash checks
import os, sys, subprocess, datetime, json, hashlib, glob, time
from google.colab import drive
drive.mount("/content/drive")
ROOT = "/content/drive/MyDrive/lora-check"
RUN = f"{ROOT}/verify_run1"; LOG_DIR = f"{RUN}/logs"
TEST = f"{ROOT}/setup_final/data/test.jsonl"
ADAPTER = f"{ROOT}/train_run1/output"
MERGED16, MERGED4 = f"{ROOT}/merge_run1/merged_fp16", f"{ROOT}/merge_run1/merged_4bit"
BASE_ID, BASE_REV = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
os.makedirs(LOG_DIR, exist_ok=True)

def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def run(cmd: str, logfile: str) -> int:
    """Run a shell command, timestamp every output line (UTC), append to a log on Drive. Raises on failure."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(LOG_DIR, logfile), "a", encoding="utf-8") as f:
        f.write(f"# {now()} $ {cmd}\n")
        for line in p.stdout:
            stamped = f"{now()} {line.rstrip()}"
            print(stamped); f.write(stamped + "\n")
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}")
    return rc

run('pip install -q "soup-cli[train]==0.78.0" transformers==5.22.1 peft==0.21.2 trl==0.29.1 bitsandbytes==0.50.2', "00_pip_install.txt")
run("pip uninstall -y torchao", "01_torchao_uninstall.txt")
run("pip freeze", "02_pip_freeze.txt")
run("nvidia-smi", "03_nvidia_smi.txt")
import torch, transformers, numpy as np
import importlib.metadata as md
assert torch.cuda.is_available(), "No GPU: switch the runtime to T4"
protocol = {"device": torch.cuda.get_device_name(0), "device_type": "cuda", "torch": torch.__version__,
            "transformers": transformers.__version__, "bitsandbytes": md.version("bitsandbytes"),
            "numpy": np.__version__, "started_utc": now()}
json.dump(protocol, open(f"{LOG_DIR}/04_protocol.json", "w"), indent=1); print(protocol)

def sha16(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
# The test data is rebuilt byte for byte, so its hash stays pinned. A retrained model is not byte identical,
# so the merged models are compared with the hashes that 03_merge recorded when it wrote them.
MADE = json.load(open(f"{ROOT}/merge_run1/logs/32_artifact_hashes.json"))
EXPECT = {TEST: "7fde246fe50f4e47"}
for d in (MERGED16, MERGED4):
    EXPECT[f"{d}/model.safetensors"] = MADE[f"{d}/model.safetensors"]
for path, want in EXPECT.items():
    got = sha16(path); print(os.path.basename(path), got, "OK" if got == want else "MISMATCH")
    assert got == want, f"{path}: hash {got} != recorded {want}. These are not the artifacts that were produced."

# %% [cell 2] Write the tested library to disk and import it
LIB = r__Q3____LIB____Q3__
open("/content/verify.py", "w", encoding="utf-8").write(LIB)
sys.path.insert(0, "/content")
import importlib, verify as V
importlib.reload(V)
print("library hash", hashlib.sha256(LIB.encode()).hexdigest()[:16])

# %% [cell 3] WEIGHTS: is merged == base + (alpha/r) B A on all 196 modules, and unchanged everywhere else?
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
BASE_PATH = snapshot_download(BASE_ID, revision=BASE_REV)
assert os.path.basename(BASE_PATH) == BASE_REV
base_sd = {k: v.to(torch.float16) for k, v in load_file(f"{BASE_PATH}/model.safetensors").items()}
merged_sd = load_file(f"{MERGED16}/model.safetensors")
modules = V.group_adapter(load_file(f"{ADAPTER}/adapter_model.safetensors"))
acfg = json.load(open(f"{ADAPTER}/adapter_config.json"))
SCALE = V.adapter_scale(acfg)
print("modules:", len(modules), "| intended merge scale alpha/r =", SCALE)

real_w = V.check_weights(base_sd, merged_sd, modules, SCALE)
print("REAL merged vs base:", json.dumps(real_w, indent=1))

def merged_at(scale):
    sd = dict(base_sd)                      # shares the untouched tensors with the base
    for key, (A, B) in modules.items():
        n = V.weight_name(key)
        sd[n] = (base_sd[n].float() + scale * (B.float() @ A.float())).to(torch.float16)
    return sd
CONTROLS = {"base relabeled as merged (unmerged adapter)": 0.0,
            "wrong scale 0.25 (Soup default r64/alpha16)": 0.25,
            "wrong scale 1.0 (alpha = r)": 1.0}
controls_w = {name: V.check_weights(base_sd, merged_at(s), modules, SCALE) for name, s in CONTROLS.items()}
for name, rep in controls_w.items():
    print(f"CONTROL {name}: passed={rep['passed']} changed={rep['n_changed']}/{rep['n_adapted']} "
          f"match={rep['n_match_expected']}/{rep['n_adapted']} median_err={rep['median_err']:.3f}")
del merged_sd
json.dump({"real": real_w, "controls": controls_w}, open(f"{LOG_DIR}/10_weights_check.json", "w"), indent=1)

# %% [cell 4] Data, tokenizer identity, models, and teacher-forced scores on the held-out schemas
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(BASE_PATH)
for d in (MERGED16, MERGED4):
    t2 = AutoTokenizer.from_pretrained(d)
    assert t2.chat_template == tok.chat_template and t2.get_vocab() == tok.get_vocab(), f"tokenizer differs in {d}"
print("tokenizer and chat template identical across base, merged, 4-bit")

parsed = [V.parse_row(json.loads(l)) for l in open(TEST, encoding="utf-8")]
exs = [V.build_example(tok, p["messages"]) for p in parsed]
groups = np.array([p["schema_key"] for p in parsed])
print("held-out rows:", len(parsed), "| schemas:", len(set(groups)), "| rows per schema:",
      sorted(np.unique(groups, return_counts=True)[1].tolist()))

def gpu_gb(): return torch.cuda.memory_allocated() / 2**30
ctrl = AutoModelForCausalLM.from_pretrained(BASE_PATH, dtype=torch.float16).to("cuda").eval()
print(f"base loaded: {gpu_gb():.2f} GiB allocated"); g0 = gpu_gb()
merged = AutoModelForCausalLM.from_pretrained(MERGED16, dtype=torch.float16).to("cuda").eval()
print(f"merged fp16 loaded: +{gpu_gb() - g0:.2f} GiB"); g1 = gpu_gb()
q4 = AutoModelForCausalLM.from_pretrained(MERGED4, device_map={"": 0}).eval()
print(f"4-bit loaded: +{gpu_gb() - g1:.2f} GiB  (fp16 weights are about 2.9 GiB)")
V.set_adapter_scale(ctrl, base_sd, modules, 0.0)          # scale 0 is exactly the base model
MODELS = {"base": ctrl, "merged": merged, "q4": q4}
PAIRS = [("base", "merged"), ("merged", "q4"), ("base", "q4")]

t0 = time.time()
sc = V.score_models(MODELS, exs, tok.pad_token_id, "cuda", batch_size=4, pairs=PAIRS)
print(f"scored in {time.time() - t0:.0f}s")
print("\nJSON-token NLL on held-out schemas (structure tokens excluded), mean [95% schema-cluster CI]")
for name in MODELS:
    m, lo, hi = V.cluster_bootstrap(sc["nll"][name], groups)
    print(f"  {name:7s} nll {m:.4f} [{lo:.4f}, {hi:.4f}]   P(<|im_end|> after JSON) {np.exp(sc['stop_lp'][name]).mean():.4f}")
for k in sc["kl"]:
    print(f"  {k:14s} KL {sc['kl'][k].mean():.5f}   same top-1 token {sc['top1'][k].mean():.4f}")

print("\nScale sweep on the base weights (the same check applied to deliberately wrong merges):")
sweep = {}
for s in (0.25, 1.0, 2.0):
    V.set_adapter_scale(ctrl, base_sd, modules, s)
    sweep[s] = V.score_models({"ctrl": ctrl}, exs, tok.pad_token_id, "cuda", batch_size=4)["nll"]["ctrl"]
    print(f"  scale {s}: nll {sweep[s].mean():.4f}")
print(f"  real merged model: nll {sc['nll']['merged'].mean():.4f}  (scale 2.0 rebuilt by me should match it)")
V.set_adapter_scale(ctrl, base_sd, modules, 0.0)
np.savez(f"{LOG_DIR}/20_teacher_forced.npz", groups=groups, **{f"nll_{k}": v for k, v in sc["nll"].items()},
         **{f"stop_{k}": v for k, v in sc["stop_lp"].items()}, **{f"sweep_{s}": v for s, v in sweep.items()})

# %% [cell 5] BEHAVIOUR: greedy generation with every decoding setting pinned (the model's own config is not trusted)
print("model generation_config says:", json.load(open(f"{MERGED16}/generation_config.json")))
print("pinned for evaluation:", V.GEN_KWARGS, "| eos = <|im_end|> only")
V.set_adapter_scale(ctrl, base_sd, modules, 0.0)
gen_scores, gen_rows = {}, {}
for name, model in MODELS.items():
    t0 = time.time()
    outs = V.generate_json(model, tok, [p["messages"] for p in parsed], "cuda", batch_size=8, max_new_tokens=300)
    gen_rows[name] = outs
    gen_scores[name] = [V.score_output(o["text"], p["gold"], p["schema"]) for o, p in zip(outs, parsed)]
    print(f"{name}: generated in {time.time() - t0:.0f}s")
print("\nBehaviour on held-out schemas, mean [95% schema-cluster CI]")
metrics = ["valid", "keys_ok", "types_ok", "exact", "field_acc"]
for name in MODELS:
    line = []
    for mt in metrics:
        m, lo, hi = V.cluster_bootstrap(np.array([s[mt] for s in gen_scores[name]]), groups)
        line.append(f"{mt} {m:.3f} [{lo:.3f},{hi:.3f}]")
    stopped = np.mean([o["stopped"] for o in gen_rows[name]])
    print(f"  {name:7s} " + " | ".join(line) + f" | stopped at <|im_end|> {stopped:.3f}")
with open(f"{LOG_DIR}/30_generations.jsonl", "w", encoding="utf-8") as f:
    for i, p in enumerate(parsed):
        f.write(json.dumps({"i": i, "schema_key": p["schema_key"], "gold": p["gold"],
                            **{n: {"text": gen_rows[n][i]["text"], "stopped": gen_rows[n][i]["stopped"],
                                   **gen_scores[n][i]} for n in MODELS}}, ensure_ascii=False) + "\n")
print("\nPer schema (valid JSON / exact match):")
for g in sorted(set(groups)):
    idx = [i for i, x in enumerate(groups) if x == g]
    cells = "  ".join(f"{n}: {np.mean([gen_scores[n][i]['valid'] for i in idx]):.2f}/{np.mean([gen_scores[n][i]['exact'] for i in idx]):.2f}"
                      for n in MODELS)
    print(f"  {list(json.loads(g))[:3]}... n={len(idx)}  {cells}")

# %% [cell 6] VERDICTS: the check on the real artifacts, then on deliberately broken ones (it must fail them)
real_v = V.trained_verdict(real_w, sc["nll"]["base"], sc["nll"]["merged"], groups)
q4_v = V.trained_verdict(None, sc["nll"]["base"], sc["nll"]["q4"], groups)
print("REAL merged :", "PASS" if real_v["passed"] else "FAIL", f"improvement {real_v['rel_improvement']:.1%}",
      "CI", tuple(round(x, 4) for x in real_v["improvement_ci"]), real_v["reasons"])
print("REAL 4-bit  :", "PASS" if q4_v["passed"] else "FAIL", f"improvement {q4_v['rel_improvement']:.1%} (behaviour only: no direct weight comparison)")
print("\nCONTROLS (every one of these should FAIL the full check):")
ctrl_nll = {"base relabeled as merged (unmerged adapter)": sc["nll"]["base"],
            "wrong scale 0.25 (Soup default r64/alpha16)": sweep[0.25], "wrong scale 1.0 (alpha = r)": sweep[1.0]}
verdicts = {}
for name in CONTROLS:
    full = V.trained_verdict(controls_w[name], sc["nll"]["base"], ctrl_nll[name], groups)
    beh = V.trained_verdict(None, sc["nll"]["base"], ctrl_nll[name], groups)
    verdicts[name] = {"full_check": full, "behaviour_only": beh}
    print(f"- {name}\n    full check: {'PASS (check missed it)' if full['passed'] else 'FAIL (caught)'} | "
          f"behaviour only: {'PASS (would miss it)' if beh['passed'] else 'FAIL (caught)'} | "
          f"loss improvement {full['rel_improvement']:.1%}")
    for r in full["reasons"]: print("      reason:", r)

LIMITS = """WHAT THIS CHECK WOULD NOT DETECT
1. Anything outside the 8 held-out schemas: other languages, longer or messier text, different prompt formats.
   Only 8 schemas means wide intervals; a pass is evidence for this distribution, not for production traffic.
2. Wrong gold labels. The dataset's provenance is unstated; the check measures agreement with the labels, not truth.
3. Regressions in other skills (forgetting, safety, over-refusal). No general-capability test is run here.
4. A prompt-template mismatch at deployment. Everything is evaluated under the exact training prompt.
5. Memorisation of near-duplicate texts shared across schemas, or leakage from the base model's pre-training.
6. Quantisation damage on rare inputs: 4-bit is compared on this one set only, with no outlier-focused inputs.
7. The pass thresholds (10 percent loss improvement, interval above zero) are my choices, not standards.
8. Exact-match scoring counts a correct paraphrase as wrong; type checks cannot judge whether a value is right."""
print("\n" + LIMITS)
jsonable = lambda o: list(o) if isinstance(o, tuple) else float(o)
out = {"protocol": protocol, "real_weights": real_w, "controls_weights": controls_w,
       "real_verdict": json.loads(json.dumps(real_v, default=jsonable)),
       "q4_verdict": json.loads(json.dumps(q4_v, default=jsonable)),
       "control_verdicts": json.loads(json.dumps(verdicts, default=jsonable)),
       "kl_top1": {k: {"kl": float(sc["kl"][k].mean()), "top1": float(sc["top1"][k].mean())} for k in sc["kl"]},
       "limits": LIMITS, "finished_utc": now()}
json.dump(out, open(f"{LOG_DIR}/50_results.json", "w"), indent=1)
print("saved", f"{LOG_DIR}/50_results.json")
'''

cells = TEMPLATE.replace("__Q3__", Q3).replace("__LIB__", LIB)
open("notebooks/04_verify_cells.py", "w", encoding="utf-8").write(cells)
subprocess.check_call([sys.executable, "scripts/make_notebook.py", "notebooks/04_verify_cells.py",
                       "notebooks/04_verify.ipynb"])
