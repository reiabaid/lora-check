"""Build notebooks/05_weights_recheck (cells .py and .ipynb) with src/lora_check/verify.py embedded.

Re-runs ONLY the weights check with the revised, derived tolerance and recomputes the verdicts from the saved
per-row losses of the first verification run. No GPU and no generation needed.

Usage (from the repo root): python scripts/build_recheck_notebook.py
"""
import subprocess
import sys

LIB = open("src/lora_check/verify.py", encoding="utf-8").read()
Q3 = "'" * 3
assert Q3 not in LIB

TEMPLATE = r'''# Weights re-check with the revised tolerance (CPU is enough; no GPU, no generation).
# Needs: verify_run1/logs/20_teacher_forced.npz and 10_weights_check.json from the first verification run.

# %% [cell 1] Setup and inputs
import os, sys, json, hashlib, datetime
from google.colab import drive
drive.mount("/content/drive")
import numpy as np, torch
ROOT = "/content/drive/MyDrive/lora-check"
OLD = f"{ROOT}/verify_run1/logs"; OUT = f"{ROOT}/verify_run1/recheck"
os.makedirs(OUT, exist_ok=True)
MERGED16 = f"{ROOT}/merge_run1/merged_fp16"; ADAPTER = f"{ROOT}/train_run1/output"
BASE_ID, BASE_REV = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
def sha16(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
assert sha16(f"{MERGED16}/model.safetensors") == "f3b5612c0fbbc5cd", "not the merged model that was verified"
print("started", datetime.datetime.now(datetime.timezone.utc).isoformat(), "| device for this check: CPU (device independent)")

# %% [cell 2] Write the tested library (now with the derived fp16 rounding floor) and import it
LIB = r__Q3____LIB____Q3__
open("/content/verify.py", "w", encoding="utf-8").write(LIB)
sys.path.insert(0, "/content")
import importlib, verify as V
importlib.reload(V)
print("library hash", hashlib.sha256(LIB.encode()).hexdigest()[:16])

# %% [cell 3] Weights check again: revised criterion next to the first run's fixed-tolerance result
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
BASE_PATH = snapshot_download(BASE_ID, revision=BASE_REV)
assert os.path.basename(BASE_PATH) == BASE_REV
base_sd = {k: v.to(torch.float16) for k, v in load_file(f"{BASE_PATH}/model.safetensors").items()}
merged_sd = load_file(f"{MERGED16}/model.safetensors")
modules = V.group_adapter(load_file(f"{ADAPTER}/adapter_model.safetensors"))
SCALE = V.adapter_scale(json.load(open(f"{ADAPTER}/adapter_config.json")))

first = json.load(open(f"{OLD}/10_weights_check.json"))["real"]
print(f"FIRST RUN (fixed tolerance 0.05): matched {first['n_match_expected']}/{first['n_adapted']}, "
      f"max_err {first['max_err']:.4f}, passed={first['passed']}")
real_w = V.check_weights(base_sd, merged_sd, modules, SCALE)
print("\nREVISED CHECK on the real merge:")
for k in ("n_adapted", "n_changed", "n_match_expected", "n_match_legacy_tol", "median_rel_change", "median_err",
          "max_err", "median_floor", "max_floor", "median_err_over_floor", "max_err_over_floor",
          "n_other", "n_other_identical", "passed"):
    print(f"  {k:24s} {real_w[k]}")

def merged_at(scale):
    sd = dict(base_sd)
    for key, (A, B) in modules.items():
        n = V.weight_name(key)
        sd[n] = (base_sd[n].float() + scale * (B.float() @ A.float())).to(torch.float16)
    return sd
CONTROLS = {"base relabeled as merged (unmerged adapter)": 0.0,
            "wrong scale 0.25 (Soup default r64/alpha16)": 0.25,
            "wrong scale 1.0 (alpha = r)": 1.0}
controls_w = {name: V.check_weights(base_sd, merged_at(s), modules, SCALE) for name, s in CONTROLS.items()}
print("\nCONTROLS (must all fail):")
for name, rep in controls_w.items():
    print(f"  {name}: passed={rep['passed']} changed={rep['n_changed']}/{rep['n_adapted']} "
          f"match={rep['n_match_expected']}/{rep['n_adapted']} median err/floor={rep['median_err_over_floor']:.1f}")
print(f"\nSeparation: real merge max err/floor {real_w['max_err_over_floor']:.2f} vs weakest control "
      f"median err/floor {min(r['median_err_over_floor'] for r in controls_w.values()):.1f}")

# %% [cell 4] Verdicts again, from the saved per-row losses of the first run (no GPU, no generation)
z = np.load(f"{OLD}/20_teacher_forced.npz", allow_pickle=True)
groups = z["groups"]
base, merged, q4 = z["nll_base"], z["nll_merged"], z["nll_q4"]
sweep = {0.25: z["sweep_0.25"], 1.0: z["sweep_1.0"]}
print("rows", len(groups), "| schemas", len(set(groups)))
real_v = V.trained_verdict(real_w, base, merged, groups)
q4_v = V.trained_verdict(None, base, q4, groups)
print("REAL merged :", "PASS" if real_v["passed"] else "FAIL", f"improvement {real_v['rel_improvement']:.1%}",
      "CI", tuple(round(x, 4) for x in real_v["improvement_ci"]), real_v["reasons"])
print("REAL 4-bit  :", "PASS" if q4_v["passed"] else "FAIL", f"improvement {q4_v['rel_improvement']:.1%} (behaviour only)")
ctrl_nll = {"base relabeled as merged (unmerged adapter)": base,
            "wrong scale 0.25 (Soup default r64/alpha16)": sweep[0.25], "wrong scale 1.0 (alpha = r)": sweep[1.0]}
verdicts = {}
for name in CONTROLS:
    full = V.trained_verdict(controls_w[name], base, ctrl_nll[name], groups)
    beh = V.trained_verdict(None, base, ctrl_nll[name], groups)
    verdicts[name] = {"full_check": full, "behaviour_only": beh}
    print(f"- {name}: full check {'PASS (missed)' if full['passed'] else 'FAIL (caught)'} | "
          f"behaviour only {'PASS (would miss it)' if beh['passed'] else 'FAIL (caught)'} | loss improvement {full['rel_improvement']:.1%}")
jsonable = lambda o: list(o) if isinstance(o, tuple) else float(o)
json.dump({"first_run_real_weights": first, "revised_real_weights": real_w, "revised_controls_weights": controls_w,
           "real_verdict": json.loads(json.dumps(real_v, default=jsonable)),
           "q4_verdict": json.loads(json.dumps(q4_v, default=jsonable)),
           "control_verdicts": json.loads(json.dumps(verdicts, default=jsonable)),
           "note": "Tolerance revised AFTER the first run failed the real merge at a fixed 0.05; see verify.check_weights."},
          open(f"{OUT}/60_recheck_results.json", "w"), indent=1)
print("saved", f"{OUT}/60_recheck_results.json")
'''

cells = TEMPLATE.replace("__Q3__", Q3).replace("__LIB__", LIB)
open("notebooks/05_weights_recheck_cells.py", "w", encoding="utf-8").write(cells)
subprocess.check_call([sys.executable, "scripts/make_notebook.py", "notebooks/05_weights_recheck_cells.py",
                       "notebooks/05_weights_recheck.ipynb"])
