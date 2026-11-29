# CLAUDE.md

Offline MT system: **Gemma 3 270M + LoRA** (`google/gemma-3-270m-it`), one model for en→es, es→en, en→fr, fr→en.
Current work: Milestone 2, a Design of Experiments on branch `m2-doe`.
The spec is `docs/M2_PLAN.md` (rationale: `docs/SE4DL_M2_Plan.pdf`, local only, never commit it).

## Jobs: never start them
**YOU NEVER START TRAINING, EVALUATION, SMOKE TESTS OR ANY OTHER JOB THAT LOADS A MODEL OR TAKES MORE THAN A FEW MINUTES.**
- You may only run `uv run pytest` (tests must never load real models or datasets from the Hub) and quick checks
  (reading files, `git`, small scripts that finish in seconds and load no model).
- Whenever something has to be run (a 50-step check, smoke test, baselines, the experiment, an evaluation),
  print the exact command, e.g. `uv run python scripts/run_doe.py --smoke ...`, and say what to look at afterwards.
  The user starts it in tmux in a separate Terminal window.

## Hard rules
- Use `uv` for everything (`uv run ...`, `uv add ...`, `uv add --dev ...`). `uv.lock` is the source of truth.
- Hardware: MacBook Pro M3 Pro, PyTorch **MPS**, **fp32**.
- **Never read, load or evaluate FLORES+ devtest** unless the user explicitly asks. The DoE uses FLORES+ **dev** only,
  loaded via `data_files=` with the dev files only (`dev/{code}.jsonl`). DoE modules and `src/offline_translator/`
  must not contain the string `devtest`.
- Never run M1 cleaning again (`scripts/prepare_data.py` reads devtest for decontamination).
- Never commit weights, `runs/`, `data/`, `mlflow.db`/MLflow artifacts, per-sentence FLORES outputs (licence)
  or `docs/SE4DL_M2_Plan.pdf`. Results CSVs and aggregate scores are fine.
- Names: "Gemma 3 270M + LoRA", "OPUS-MT Marian", "TranslateGemma 4B".
- Python 3.12: type hints, small modules, dataclasses for config, pytest tests for new logic.
- Do not change training/eval behaviour or CLI defaults of the M1 scripts (`scripts/train.py`, `scripts/run_eval.py`,
  `scripts/translate.py`, `scripts/merge.py`, `scripts/prepare_data.py`) unless the spec says so.
  DoE-only settings are new options that only the DoE path switches on.
- Do not change code while the experiment runs (after `git tag m2-doe-v1`) unless the user asks.
- If a bug is found after `m2-doe-v1`: fix it, create a new tag, and re-run every affected run.
  Never mix code versions inside one experiment.

## Workflow
- Work in the stages agreed with the user; stop after each stage, show the diff and wait for approval.
- Run `uv run pytest` before every commit.
- At the end of every stage, after the detailed explanation, add a block titled **COMPACT REPORT** in ONE code block,
  at most 15 lines, so the user can copy it as it is. Fixed lines, facts only, no explanations,
  no numbers the user did not ask for:
  ```
  STAGE: letter, commit hash
  CHANGED: files, new or modified
  TESTS: N passed, M failed, K skipped (and why), the command
  MODEL LOADED BY CLAUDE: no (anything run that loads a model; must always be "no")
  M1 BEHAVIOUR: unchanged, or what changed
  DEVIATIONS FROM SPEC: none, or list
  DECISIONS NEEDED FROM ME: none, or questions
  COMMANDS FOR ME TO RUN: exact commands, or none
  WHAT I SHOULD CHECK: at most 3 points
  RISKS: at most 3 points
  ```
