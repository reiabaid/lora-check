# AI-tool disclosure log

Tool: Claude (Claude Code). The last two columns are filled in by Reia.

| Where | How AI was used | Accepted? | What I verified, changed or redid myself |
|---|---|---|---|
| Memory estimator (`membudget.py` and tests) | Drafted the formulas, defaults and tests | | |
| Task and schedule planning | Reviewed the brief, schedule and optional extras | | |
| Model comparison | Web search and a comparison of three candidates | | |
| Dataset choice (`suneeldk/text-json`) | Web search; dataset card read through a helper agent | | |
| Soup commands | Documentation read through a helper agent | | |
| Predictions (`notes/predictions.md`, including Addendum A) | Drafted with AI assistance | | |
| Cell 9 (`soup data lint`) | Included `lint` for SFT data. It only supports preference data and exited with code 3 | N/A | |
| Cell 4b (raw file reader and byte repair) | Drafted after cell 5 failed on 4 non-UTF-8 rows | | |
| Cell 6 (split by schema) | Drafted. Two bugs found later and fixed: set iteration order and CRLF newlines | | |
| Loss mask check | Read the soup-cli 0.78.0 source and ran Soup's masking function locally on real rows | | |
| Setup findings (`notes/setup_findings.md`) | Summary drafted from the executed notebook outputs | | |
| Training config and notebook (`configs/train_lora.yaml`, `notebooks/02_train_cells.py`) | Drafted. Config checked offline against Soup's own schema loader, including two negative controls | | |
| Merge notebook (`notebooks/03_merge_cells.py`) | Drafted; commands checked against Soup's merge source | | |
| Verification library and notebook (`src/lora_check/verify.py`, `tests/test_verify.py`, `notebooks/04_verify_cells.py`) | Drafted; 21 unit tests and a local run of the notebook's cell code on a tiny model | | |
| Setup notebook cells | Drafted. Run and checked in Colab by me | | |
