# AI-tool disclosure log

Tool: Claude (Claude Code). Reia fills the last two columns herself.

| Where | What Claude did | Accepted? | What I verified or redid myself |
|---|---|---|---|
| Memory estimator (`membudget.py` + tests) | Wrote the formulas, defaults and 8 tests | | Re-check formulas, and Qwen config values against the real config.json |
| Task/brief review | Reviewed the brief, schedule and extras list | | |
| Project naming | Suggested names; picked `lora-check` was Reia's choice | | |
| Model comparison | Web-searched; compared 3 candidates | | Check Qwen2.5-3B licence and Llama gating on the model cards |
| Dataset choice (`suneeldk/text-json`) | Found via web search; card read by a subagent | | Open the dataset yourself; confirm columns, row count and licence |
| Soup commands | Read via a subagent from PyPI/GitHub docs | | Run `soup --help`, `soup data doctor --help` and confirm flags |
| Predictions (`notes/predictions.md`) | Drafted ALL answers and reasons at Reia's request, after seeing the estimator output once | | Read and edit each one before committing. State in the report that these were Claude-drafted. |
| Setup cells (`notebooks/01_setup_cells.py`) | Wrote them; NOT run by Claude | | Run in Colab; fix whatever breaks and note it |
