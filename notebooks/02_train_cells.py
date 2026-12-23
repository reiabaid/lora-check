# Training phase (Colab, T4). Run top to bottom. Nothing here is hidden: failures raise.
# Needs the setup run's data in Drive: lora-check/setup_final/data (train.jsonl, test.jsonl).

# %% [cell 1] Setup, data integrity check, environment record (new log folder for this run)
import os, sys, subprocess, datetime, json, hashlib, shutil, glob
from google.colab import drive
drive.mount("/content/drive")
RUN = "/content/drive/MyDrive/lora-check/train_run1"
LOG_DIR = f"{RUN}/logs"
SRC_DATA = "/content/drive/MyDrive/lora-check/setup_final/data"
DATA_DIR = "/content/data"
os.makedirs(LOG_DIR, exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)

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

# Copy data locally and verify it is exactly the data from the setup run (hashes recorded there).
EXPECTED = {"train.jsonl": "24cb03b0232c5c55", "test.jsonl": "7fde246fe50f4e47"}
for name, want in EXPECTED.items():
    shutil.copy(f"{SRC_DATA}/{name}", f"{DATA_DIR}/{name}")
    got = hashlib.sha256(open(f"{DATA_DIR}/{name}", "rb").read()).hexdigest()[:16]
    print(name, got, "OK" if got == want else "MISMATCH")
    assert got == want, f"{name} hash {got} != expected {want}: wrong data, stop"
print("rows:", {n: sum(1 for _ in open(f"{DATA_DIR}/{n}", encoding="utf-8")) for n in EXPECTED})

run('pip install -q "soup-cli[train]==0.78.0" transformers==5.22.1 peft==0.21.2 trl==0.29.1 bitsandbytes==0.50.2', "00_pip_install.txt")
run("pip freeze", "01_pip_freeze.txt")
run("soup --version", "02_soup_version.txt")
run("nvidia-smi", "03_nvidia_smi_before.txt")

# %% [cell 2] Write the training config (identical to configs/train_lora.yaml in the repo)
CONFIG = r"""# fp16 LoRA SFT for Qwen2.5-1.5B-Instruct on the schema-split JSON extraction data.
# Every value is explicit on purpose. Soup's defaults would silently change the experiment:
#   quantization default is 4bit (QLoRA), lora r=64/alpha=16 (scale 0.25), target_modules auto,
#   lr 2e-5, batch auto, val_split 0.1 by ROW (leaks schemas), seed unset.
base: Qwen/Qwen2.5-1.5B-Instruct
task: sft
data:
  train: /content/data/train.jsonl
  format: chatml
  val_split: 0.0                 # no row-level validation split; held-out evaluation uses test.jsonl (by schema)
  max_length: 512                # longest training example is 423 tokens, so nothing is truncated
  train_on_responses_only: true
training:
  epochs: 3
  lr: 2.0e-4
  batch_size: 2                  # matches the settings in notes/predictions.md
  gradient_accumulation_steps: 8 # effective batch 16
  seed: 1234
  data_seed: 1234
  warmup_ratio: 0.03
  weight_decay: 0.01
  max_grad_norm: 1.0
  scheduler: cosine
  save_steps: 100
  logging_steps: 5
  quantization: none             # fp16 LoRA, NOT QLoRA: merge then quantize afterwards
  gradient_checkpointing: false
  lora:
    r: 16
    alpha: 32                    # scale alpha/r = 2
    dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
output: /content/drive/MyDrive/lora-check/train_run1/output"""
CFG_PATH = "/content/train_lora.yaml"
open(CFG_PATH, "w", encoding="utf-8").write(CONFIG)
shutil.copy(CFG_PATH, f"{LOG_DIR}/train_lora.yaml")
print(CONFIG)

# %% [cell 3] Dry run: Soup validates the config and its VRAM pre-flight before any training
run(f"soup train --config {CFG_PATH} --dry-run", "10_dry_run.txt")

# %% [cell 4] Start a background GPU memory logger (1 sample per second, raw CSV to Drive)
MEM_CSV = f"{LOG_DIR}/gpu_mem_train.csv"
mem_proc = subprocess.Popen(
    ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
     "--format=csv", "-l", "1", "-f", MEM_CSV])
print("memory logger started, pid", mem_proc.pid, "->", MEM_CSV)

# %% [cell 5] Fix the torchao conflict (recorded), then TRAIN. Long cell. Keep any error text, do not re-run silently.
# Attempt 1 failed (exit 3): `soup train` needs --yes because Colab has no TTY to answer the confirmation.
# Attempt 2 failed: Colab's preinstalled torchao 0.10.0 conflicts with peft 0.21.2. Soup's own message says to uninstall it.
run("pip freeze | grep -i -E 'torchao|^peft|^torch=|^transformers'", "04_torchao_before.txt")
run("pip uninstall -y torchao", "05_torchao_uninstall.txt")
run("pip freeze | grep -i -E 'torchao|^peft|^torch=|^transformers' || true", "06_torchao_after.txt")

t0 = now()
print("train start", t0)
run(f"soup train --config {CFG_PATH} --yes", "20_train.txt")
print("train end", now(), "(started", t0 + ")")

# %% [cell 6] Stop the logger, report the measured peak GPU memory
mem_proc.terminate(); mem_proc.wait()
run("nvidia-smi", "30_nvidia_smi_after.txt")
import csv, re
rows = list(csv.reader(open(MEM_CSV, encoding="utf-8")))[1:]
used = [(int(re.search(r"\d+", r[1]).group()), r[0]) for r in rows if len(r) > 1 and re.search(r"\d+", r[1])]
peak = max(used, key=lambda x: x[0])   # key on MiB only: ties keep the FIRST time the peak was reached (a plain max() picked the last)
print(f"samples: {len(used)} | PEAK memory.used = {peak[0]} MiB at {peak[1].strip()} (of 15360 MiB)")
print("note: nvidia-smi shows what PyTorch's allocator has reserved, not what the tensors need.")

# %% [cell 7] Did the adapter change? Weight norms of every LoRA matrix (first piece of part-2 evidence)
import torch
from safetensors.torch import load_file
out_dir = "/content/drive/MyDrive/lora-check/train_run1/output"
files = glob.glob(f"{out_dir}/**/adapter_model.safetensors", recursive=True)
print("adapter files:", files)
assert files, "no adapter_model.safetensors found under the output folder: inspect it before going on"
sd = load_file(sorted(files)[-1])
A = {k: v.float().norm().item() for k, v in sd.items() if "lora_A" in k}
B = {k: v.float().norm().item() for k, v in sd.items() if "lora_B" in k}
print("lora_A tensors:", len(A), "| lora_B tensors:", len(B), "(expect 28 layers x 7 modules = 196 each)")
import statistics
for name, d in (("A", A), ("B", B)):
    v = sorted(d.values())
    print(f"{name} norms: min {v[0]:.4f} median {statistics.median(v):.4f} max {v[-1]:.4f}")
zero_B = [k for k, v in B.items() if v == 0.0]
print("lora_B matrices that are still exactly zero:", len(zero_B))
json.dump({"A": A, "B": B}, open(f"{LOG_DIR}/40_adapter_norms.json", "w"), indent=1)
assert not zero_B, "some B matrices never moved from their zero init: those layers did not train"
