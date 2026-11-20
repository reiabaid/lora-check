# Colab setup cells. Paste each "# %%" block into its own cell, in order.
# NOT run by Claude: the dataset layout is unverified, so cells assert instead of assuming.
# Runtime: Runtime > Change runtime type > T4 GPU. Python must be 3.11-3.13 (Soup requirement).

# %% [cell 1] Environment record (first raw artifacts)
import os, sys, subprocess, datetime, json, random, hashlib
LOG_DIR = "/content/drive/MyDrive/lora-check/logs"   # Drive, so a Colab disconnect loses nothing
DATA_DIR = "/content/drive/MyDrive/lora-check/data"
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(LOG_DIR, exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)

def run(cmd: str, logfile: str) -> int:
    """Run a shell command, prefix every output line with a UTC timestamp, tee to a log on Drive."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(LOG_DIR, logfile), "a", encoding="utf-8") as f:
        f.write(f"# {datetime.datetime.utcnow().isoformat()}Z $ {cmd}\n")
        for line in p.stdout:
            stamped = f"{datetime.datetime.utcnow().isoformat()}Z {line.rstrip()}"
            print(stamped); f.write(stamped + "\n")
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}")   # no silent failures
    return rc

print(sys.version)
run("nvidia-smi", "00_nvidia_smi_setup.txt")

# %% [cell 2] Install Soup (quote the extra). Then record exact versions.
run('pip install "soup-cli[train]"', "01_pip_install.txt")
run("pip freeze", "02_pip_freeze.txt")
run("soup --version", "03_soup_version.txt")
run("soup --help", "04_soup_help.txt")            # confirm real command names before using them
run("soup data doctor --help", "05_doctor_help.txt")
# If Colab's Python is outside 3.11-3.13 the install fails: keep the error, it is a result.

# %% [cell 3] Seeds (every source of randomness) and fixed config
SEED = 1234
random.seed(SEED)
import numpy as np, torch
np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET = "suneeldk/text-json"
print({"seed": SEED, "model": MODEL, "dataset": DATASET, "cuda": torch.cuda.is_available(),
       "torch": torch.__version__})
assert torch.cuda.is_available(), "No GPU: switch the runtime to T4"

# %% [cell 4] Load dataset and LOOK at the raw layout before parsing anything
from datasets import load_dataset
ds = load_dataset(DATASET)
print(ds)                                   # splits and sizes as shipped
train = ds["train"]
print("columns:", train.column_names, "rows:", len(train))
print("RAW ROW 0 (repr, so hidden whitespace/special chars are visible):")
print(repr(train[0]))

# %% [cell 5] Parse into (input, schema, output). Fail loudly on any row that does not parse.
import re
assert "text" in train.column_names, "layout differs from the card: inspect cell 4 output and adapt"
PAT = re.compile(r"###\s*Input:\s*(.*?)\s*###\s*Schema:\s*(.*?)\s*###\s*Output:\s*(.*)\Z", re.S)
rows, bad = [], []
for i, ex in enumerate(train):
    m = PAT.match(ex["text"])
    if not m:
        bad.append(i); continue
    inp, schema, out = (g.strip() for g in m.groups())
    try:
        json.loads(out); json.loads(schema)
    except json.JSONDecodeError as e:
        bad.append((i, str(e))); continue
    rows.append({"id": i, "input": inp, "schema": schema, "output": out})
print(f"parsed {len(rows)} / {len(train)}; failed {len(bad)}")
json.dump(bad, open(os.path.join(LOG_DIR, "06_parse_failures.json"), "w"))
# Do NOT drop failures silently: they are recorded above. Decide explicitly whether to continue.
assert len(bad) == 0, f"{len(bad)} rows did not parse; see 06_parse_failures.json and decide"

# %% [cell 6] Split BY SCHEMA (schema = unit of independence), then save with hashes
from collections import defaultdict
by_schema = defaultdict(list)
for r in rows:
    by_schema[json.dumps(json.loads(r["schema"]), sort_keys=True)].append(r)   # canonicalise key order
print("distinct schemas:", len(by_schema), "(card says 53)")
schemas = sorted(by_schema)                      # sorted -> deterministic before seeded shuffle
rng = random.Random(SEED); rng.shuffle(schemas)
n_test = max(1, round(0.1 * len(schemas)))       # ~10% of schemas held out entirely
test_s, train_s = set(schemas[:n_test]), set(schemas[n_test:])
assert not (test_s & train_s)
test = [r for s in test_s for r in by_schema[s]]
tr = [r for s in train_s for r in by_schema[s]]
print(f"train rows {len(tr)} ({len(train_s)} schemas) | test rows {len(test)} ({len(test_s)} schemas)")
# Exact-text overlap between train and test inputs (cheap leakage check):
ov = {r["input"] for r in tr} & {r["input"] for r in test}
print("identical input texts across train/test:", len(ov)); assert len(ov) == 0

SYSTEM = "You extract information from text into JSON that follows the given schema. Output only JSON."
def to_messages(r):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{r['schema']}\n\nText:\n{r['input']}"},
        {"role": "assistant", "content": r["output"]}]}
for name, data in (("train", tr), ("test", test)):
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in data: f.write(json.dumps(to_messages(r), ensure_ascii=False) + "\n")
    print(path, hashlib.sha256(open(path, "rb").read()).hexdigest()[:16])

# %% [cell 7] EYEBALL the template: decoded samples, special tokens, EOS
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
print("eos_token:", tok.eos_token, tok.eos_token_id, "| pad_token:", tok.pad_token, tok.pad_token_id)
print("bos_token:", tok.bos_token)
for k in (0, 1, 2):
    msgs = [json.loads(l) for l in open(os.path.join(DATA_DIR, "train.jsonl"), encoding="utf-8")][k]["messages"]
    text = tok.apply_chat_template(msgs, tokenize=False)           # as TRAINING would render it
    ids = tok.apply_chat_template(msgs, tokenize=True)
    ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
    print(f"\n===== SAMPLE {k}: {len(ids)} tokens =====")
    print(text)                                                    # special tokens visible as text
    print("last 8 token ids:", ids[-8:], "->", [tok.decode([i]) for i in ids[-8:]])
    print("ends with an end-of-turn token:", tok.decode(ids[-2:]).replace("\n", "\\n"))
# YOU decide by eye: is the assistant turn closed by <|im_end|>? Is there exactly one system block?
# Does the template inject its own default system prompt that duplicates ours?

# %% [cell 8] Token-length budget (feeds the memory estimate and the truncation check)
lens = []
for l in open(os.path.join(DATA_DIR, "train.jsonl"), encoding="utf-8"):
    m = json.loads(l)["messages"]
    ids = tok.apply_chat_template(m, tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    lens.append(len(ids))
import numpy as np
print("tokens: min", min(lens), "median", int(np.median(lens)), "p95", int(np.percentile(lens, 95)), "max", max(lens))
for cap in (512, 768, 1024):
    print(f"examples truncated at max_length={cap}: {sum(x > cap for x in lens)} / {len(lens)}")
# A truncated example loses its closing JSON and its end-of-turn token: silent failure candidate.

# %% [cell 9] Soup's own data checks (save the raw output)
run(f"soup data validate {DATA_DIR}/train.jsonl", "07_soup_validate.txt")
run(f"soup data inspect {DATA_DIR}/train.jsonl", "08_soup_inspect.txt")
run(f"soup data doctor {DATA_DIR}/train.jsonl --model {MODEL} --show-mask 2", "09_soup_doctor.txt")
run(f"soup data lint {DATA_DIR}/train.jsonl", "10_soup_lint.txt")
run(f"soup data leakage --train {DATA_DIR}/train.jsonl --eval {DATA_DIR}/test.jsonl", "11_soup_leakage.txt")
# Compare Soup's verdicts against what you saw by eye in cell 7 (did it flag anything you caught, or miss it?).
