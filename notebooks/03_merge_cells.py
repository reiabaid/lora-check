# Merge and 4-bit phase (Colab, T4). Run top to bottom. Failures raise, nothing is hidden.
# Needs: lora-check/train_run1/output (the trained adapter) in Drive.

# %% [cell 1] Setup, helpers, base-revision pin, provenance of the adapter
import os, sys, subprocess, datetime, json, hashlib, shutil, glob, threading, time
from google.colab import drive
drive.mount("/content/drive")
RUN = "/content/drive/MyDrive/lora-check/merge_run1"
LOG_DIR = f"{RUN}/logs"
ADAPTER = "/content/drive/MyDrive/lora-check/train_run1/output"
OUT_FP16, OUT_4BIT = "/content/merged_fp16", "/content/merged_4bit"     # local disk, copied to Drive at the end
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
run("pip uninstall -y torchao", "01_torchao_uninstall.txt")     # Colab preinstalls a version that breaks peft (seen in training)
run("pip freeze", "02_pip_freeze.txt")
run("soup --version", "03_soup_version.txt")

# Pin the base: download EXACTLY the revision that was trained and merge against that local snapshot,
# so a moved 'main' on the Hub cannot silently change the base.
from huggingface_hub import snapshot_download
BASE_PATH = snapshot_download(BASE_ID, revision=BASE_REV)
assert os.path.basename(BASE_PATH) == BASE_REV, f"snapshot {BASE_PATH} is not revision {BASE_REV}"
print("base pinned:", BASE_PATH)

ad = f"{ADAPTER}/adapter_model.safetensors"
print("adapter sha256[:16]:", hashlib.sha256(open(ad, "rb").read()).hexdigest()[:16], "| bytes", os.path.getsize(ad))
cfg = json.load(open(f"{ADAPTER}/adapter_config.json"))
assert cfg["r"] == 16 and cfg["lora_alpha"] == 32 and len(cfg["target_modules"]) == 7, cfg
print("adapter config OK: r", cfg["r"], "alpha", cfg["lora_alpha"], "targets", sorted(cfg["target_modules"]))
run("nvidia-smi", "04_nvidia_smi_before.txt")

# %% [cell 2] Start memory loggers: GPU (nvidia-smi, 1 s) and host RAM (psutil, 1 s) + phase markers
import psutil
GPU_CSV = f"{LOG_DIR}/gpu_mem_merge.csv"
gpu_proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                             "--format=csv", "-l", "1", "-f", GPU_CSV])
RAM_CSV = f"{LOG_DIR}/host_ram_merge.csv"
stop_ram = threading.Event()
def _ram_logger():
    with open(RAM_CSV, "w", encoding="utf-8") as f:
        f.write("timestamp_utc,ram_used_mib\n")
        while not stop_ram.is_set():
            f.write(f"{now()},{psutil.virtual_memory().used // 2**20}\n"); f.flush(); time.sleep(1)
ram_thread = threading.Thread(target=_ram_logger, daemon=True); ram_thread.start()
PHASES = {}
def phase_start(name): PHASES[name] = [now(), None]; print("PHASE START", name, PHASES[name][0])
def phase_end(name): PHASES[name][1] = now(); print("PHASE END  ", name, PHASES[name][1])
time.sleep(3)
print("loggers running")

# %% [cell 3] MERGE to fp16: fold the adapter into the pinned base
phase_start("merge_fp16")
run(f"soup merge --adapter {ADAPTER} --base {BASE_PATH} --output {OUT_FP16} --dtype float16", "10_merge_fp16.txt")
phase_end("merge_fp16")

# %% [cell 4] QUANTIZE to 4-bit (bitsandbytes) through Soup's merge path
phase_start("merge_4bit")
run(f"soup merge --adapter {ADAPTER} --base {BASE_PATH} --output {OUT_4BIT} --dtype float16 --save-format 4bit", "11_merge_4bit.txt")
phase_end("merge_4bit")

# %% [cell 5] Stop loggers and report measured peaks per phase
gpu_proc.terminate(); gpu_proc.wait(); stop_ram.set(); ram_thread.join()
run("nvidia-smi", "20_nvidia_smi_after.txt")
import csv, re
def parse(ts): return datetime.datetime.fromisoformat(ts).replace(tzinfo=None)
gpu = []
for r in list(csv.reader(open(GPU_CSV, encoding="utf-8")))[1:]:
    m = re.search(r"\d+", r[1]) if len(r) > 1 else None
    if m: gpu.append((datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), int(m.group())))
ram = [(parse(r[0]), int(r[1])) for r in list(csv.reader(open(RAM_CSV, encoding="utf-8")))[1:] if len(r) == 2]
base_gpu = min(v for _, v in gpu[:5]); base_ram = min(v for _, v in ram[:5])
print(f"baseline before merge: GPU {base_gpu} MiB, host RAM {base_ram} MiB")
summary = {}
for name, (a, b) in PHASES.items():
    a, b = parse(a), parse(b)
    g = max(v for t, v in gpu if a <= t <= b); h = max(v for t, v in ram if a <= t <= b)
    summary[name] = {"seconds": (b - a).total_seconds(), "gpu_peak_mib": g, "ram_peak_mib": h,
                     "gpu_peak_above_baseline_mib": g - base_gpu, "ram_peak_above_baseline_mib": h - base_ram}
    print(name, summary[name])
json.dump({"baseline": {"gpu_mib": base_gpu, "ram_mib": base_ram}, "phases": summary},
          open(f"{LOG_DIR}/21_phase_peaks.json", "w"), indent=1)

# %% [cell 6] What did we produce? Sizes, configs, and the stop-token settings
run(f"du -sh {OUT_FP16} {OUT_4BIT}", "30_sizes.txt")
run(f"ls -la {OUT_FP16} {OUT_4BIT}", "31_listing.txt")
for d in (OUT_FP16, OUT_4BIT):
    c = json.load(open(f"{d}/config.json"))
    print(d, "| dtype:", c.get("dtype", c.get("torch_dtype")), "| quantization_config:", c.get("quantization_config"),
          "| pad/eos in config:", c.get("pad_token_id"), c.get("eos_token_id"))
    gp = f"{d}/generation_config.json"
    print("   generation_config:", json.load(open(gp)) if os.path.exists(gp) else "MISSING")

# %% [cell 7] Copy the artifacts to Drive (they live on local disk until now) and record hashes
for d in (OUT_FP16, OUT_4BIT):
    dst = f"{RUN}/{os.path.basename(d)}"
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(d, dst); print("copied", dst)
hashes = {}
for d in (f"{RUN}/merged_fp16", f"{RUN}/merged_4bit"):
    for f in sorted(glob.glob(f"{d}/*.safetensors")):
        hashes[f] = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
json.dump(hashes, open(f"{LOG_DIR}/32_artifact_hashes.json", "w"), indent=1)
print(json.dumps(hashes, indent=1))
