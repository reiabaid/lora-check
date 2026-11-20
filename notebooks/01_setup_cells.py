# Colab setup cells. Paste each "# %%" block into its own cell, in order.
# NOT run by Claude: the dataset layout is unverified, so cells assert instead of assuming.
# Runtime: Runtime > Change runtime type > T4 GPU. Python must be 3.11-3.13 (Soup requirement).

# %% [cell 1] Environment record (first raw artifacts)
import os, sys, subprocess, datetime, json, random, hashlib
LOG_DIR = "/content/drive/MyDrive/lora-check/setup_final/logs"   # NEW folder: the first run's logs stay untouched in lora-check/logs
DATA_DIR = "/content/drive/MyDrive/lora-check/setup_final/data"
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(LOG_DIR, exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)

def run(cmd: str, logfile: str) -> int:
    """Run a shell command, prefix every output line with a UTC timestamp, tee to a log on Drive."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(LOG_DIR, logfile), "a", encoding="utf-8") as f:
        f.write(f"# {datetime.datetime.now(datetime.timezone.utc).isoformat()}Z $ {cmd}\n")
        for line in p.stdout:
            stamped = f"{datetime.datetime.now(datetime.timezone.utc).isoformat()}Z {line.rstrip()}"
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

# %% [cell 4b] Read the raw file ourselves and REPAIR the 4 wrong-encoding bytes, recording every repair.
# Cell 5 found 4 rows that are not valid UTF-8 (lines 11, 13, 21, 30). Their bad bytes decode in cp1252 to
# pound, euro, euro and a curly apostrophe. Only the single invalid bytes are repaired; valid UTF-8 is untouched.
import codecs
from huggingface_hub import hf_hub_download
raw_path = hf_hub_download("suneeldk/text-json", "dataset.jsonl", repo_type="dataset")
repairs, cur_line = [], [0]
def _cp1252_one_byte(e):
    """Error handler: map ONE invalid byte through cp1252. Raises if the byte is undefined there (loud)."""
    if not isinstance(e, UnicodeDecodeError):
        raise e
    bad = e.object[e.start:e.end]
    fixed = bad.decode("cp1252")
    repairs.append({"line": cur_line[0], "byte": hex(bad[0]), "char": fixed, "offset": e.start})
    return fixed, e.end
codecs.register_error("cp1252_one_byte", _cp1252_one_byte)
texts, undecodable = [], []          # undecodable stays empty: nothing is excluded any more
with open(raw_path, "rb") as f:
    for i, line in enumerate(f):
        assert line.strip(), f"blank line at {i}: inspect the file"
        cur_line[0] = i
        obj = json.loads(line.decode("utf-8", errors="cp1252_one_byte"))
        assert "text" in obj, f"line {i} has no 'text' key: {list(obj)}"
        texts.append((i, obj["text"]))
print(f"lines {len(texts)} | repaired bytes {len(repairs)}")
for r in repairs:
    t = dict(texts)[r["line"]]
    k = t.index(r["char"])
    print(r, "->", repr(t[max(0, k - 25): k + 25]))      # eyeball each repaired spot
# Pinned expectations from the first run. If the data changes these fail loudly instead of passing quietly.
assert len(repairs) == 4, f"expected 4 repairs, got {len(repairs)}"
assert {r["char"] for r in repairs} <= {"£", "€", "’"}, "unexpected repaired character"
json.dump(repairs, open(os.path.join(LOG_DIR, "06a_repaired_bytes.json"), "w"), indent=1, ensure_ascii=False)

# %% [cell 5] Parse into (input, schema, output). Fail loudly on any row that does not parse.
import re
PAT = re.compile(r"###\s*Input:\s*(.*?)\s*###\s*Schema:\s*(.*?)\s*###\s*Output:\s*(.*)\Z", re.S)
rows, bad = [], []
for i, text in texts:
    m = PAT.match(text)
    if not m:
        bad.append(i); continue
    inp, schema, out = (g.strip() for g in m.groups())
    try:
        json.loads(out); json.loads(schema)
    except json.JSONDecodeError as e:
        bad.append((i, str(e))); continue
    rows.append({"id": i, "input": inp, "schema": schema, "output": out})
print(f"parsed {len(rows)} / {len(texts)} decodable rows; parse failures {len(bad)}; "
      f"excluded as undecodable {len(undecodable)}; total {len(texts) + len(undecodable)}")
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
TEST_SCHEMAS = 8     # whole schemas held out. First run used 5 (170 rows): too few units for a usable CI.
test_list, train_list = schemas[:TEST_SCHEMAS], schemas[TEST_SCHEMAS:]
assert not (set(test_list) & set(train_list))
# Iterate LISTS, not sets: iterating a set of strings has a different order in every Python process
# (hash randomisation), which would change the row order and the file hashes between runs.
test = [r for s in test_list for r in by_schema[s]]
tr = [r for s in train_list for r in by_schema[s]]
print(f"train rows {len(tr)} ({len(train_list)} schemas) | test rows {len(test)} ({len(test_list)} schemas)")
for s in test_list:
    print(f"  test schema ({len(by_schema[s])} rows): fields =", list(json.loads(s)))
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
    with open(path, "w", encoding="utf-8", newline="\n") as f:    # fixed newline: same hash on any OS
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
# `soup data lint` is NOT run: it only supports preference data (chosen/rejected) and kto, and exits 3 on SFT data.
# (Found by running it. Claude assumed it applied to SFT data. See notes/disclosure.md.)
run(f"soup data leakage --train {DATA_DIR}/train.jsonl --eval {DATA_DIR}/test.jsonl", "11_soup_leakage.txt")
# Compare Soup's verdicts against what you saw by eye in cell 7 (did it flag anything you caught, or miss it?).

# %% [cell 10] What does Soup put in the loss? Read Soup's own masking code (doctor said: MINOR, heuristic).
import importlib.metadata as md
dist = md.distribution("soup-cli")
py = [str(dist.locate_file(f)) for f in dist.files if str(f).endswith(".py")]
print(len(py), "python files in soup-cli")
hits = subprocess.run(["grep", "-n", "-i", "-E", "assistant_only|assistant_masks|generation_marker|role.prefix"] + py,
                      capture_output=True, text=True).stdout
print(hits[:8000])
open(os.path.join(LOG_DIR, "12_soup_mask_code_grep.txt"), "w", encoding="utf-8").write(hits)
