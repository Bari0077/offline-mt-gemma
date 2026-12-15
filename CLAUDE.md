# CLAUDE.md

Offline MT system: **Gemma 3 270M + LoRA** (`google/gemma-3-270m-it`), one model for en→es, es→en, en→fr, fr→en.
Current work: **Milestone 3** (UI + Docker) on branch `m3`; see "Milestone 3" below.
Milestone 2 (done): a Design of Experiments on branch `m2-doe`; spec `docs/M2_PLAN.md`
(rationale: `docs/SE4DL_M2_Plan.pdf`, local only, never commit it).
"The user" in this file means whichever team member runs the session (Baran, Vuslat or Hugo).

## Jobs: never start them
**YOU NEVER START TRAINING, EVALUATION, SMOKE TESTS OR ANY OTHER JOB THAT LOADS A MODEL OR TAKES MORE THAN A FEW MINUTES.**
- You may only run `uv run pytest` (tests must never load real models or datasets from the Hub) and quick checks
  (reading files, read-only `git`, small scripts that finish in seconds and load no model).
- Whenever something has to be run (a 50-step check, smoke test, baselines, the experiment, an evaluation),
  print the exact command, e.g. `uv run python scripts/run_doe.py --smoke ...`, and say what to look at afterwards.
  The user starts it in tmux in a separate Terminal window.

## Git: never change history or the remote
**YOU NEVER RUN `git commit`, `git push`, `git tag`, `git rebase` OR ANY OTHER COMMAND THAT CHANGES GIT HISTORY OR THE REMOTE.**
The user does all of it. Read-only git (`status`, `diff`, `log`, `show`) is fine. At the end of a stage, give the
exact `git add` and `git commit -m` commands in the COMPACT REPORT instead.
- Commit messages: one line, imperative. Never add `Co-Authored-By`, `Claude-Session`, any mention of Claude or AI,
  or any other attribution line. If a tool or setting would add one, tell the user instead of committing.

## Hard rules
- Use `uv` for everything (`uv run ...`, `uv add ...`, `uv add --dev ...`). `uv.lock` is the source of truth.
- Hardware: M2 (training, DoE, evaluation): MacBook Pro M3 Pro, PyTorch **MPS**, **fp32**.
  M3 app: **CPU**, **fp32** (also inside Docker).
- **Never read, load or evaluate FLORES+ devtest** unless the user explicitly asks. The DoE uses FLORES+ **dev** only,
  loaded via `data_files=` with the dev files only (`dev/{code}.jsonl`). DoE modules and `src/offline_translator/`
  must not contain the string `devtest`, except `src/offline_translator/devtest_eval.py` and `scripts/eval_devtest.py`
  (stage G, the only code allowed to load FLORES+ devtest; the user runs it).
- Never run M1 cleaning again (`scripts/prepare_data.py` reads devtest for decontamination).
- Never commit weights, `runs/`, `data/`, `mlflow.db`/MLflow artifacts, per-sentence FLORES outputs (licence)
  or `docs/SE4DL_M2_Plan.pdf`. Results CSVs and aggregate scores are fine.
  One exception: `release/adapter/*.safetensors`, the final LoRA adapter shipped for M3, is committed.
- Names: "Gemma 3 270M + LoRA", "OPUS-MT Marian", "TranslateGemma 4B".
- Python 3.12: type hints, small modules, dataclasses for config, pytest tests for new logic.
- Do not change training/eval behaviour or CLI defaults of the M1 scripts (`scripts/train.py`, `scripts/run_eval.py`,
  `scripts/translate.py`, `scripts/merge.py`, `scripts/prepare_data.py`) unless the spec says so.
  DoE-only settings are new options that only the DoE path switches on.
- Do not change code while the experiment runs (after `git tag m2-doe-v1`) unless the user asks.
- If a bug is found after `m2-doe-v1`: fix it, create a new tag, and re-run every affected run.
  Never mix code versions inside one experiment.

## Milestone 3: UI + Docker
- Goal: a simple UI for the translator and a Docker image that runs it on other computers.
- Presentation and demo: **Thursday 17 December 2026**. Test machines: our 3 Macs (arm64) and one external
  Windows or Ubuntu PC (probably amd64). The image must work on `linux/arm64` and `linux/amd64`.
- Branches: `m3` (integration, merged by Baran), `m3-engines`, `m3-ui`, `m3-docker`.
- App package `src/offline_translator/app/`:
  - `contract.py`: shared contract (limits, engine ids, error codes, `TranslationService` Protocol,
    `validate_request`). Every service calls `validate_request` and translates the text it returns.
  - `fake.py`: `FakeTranslationService`, no model. `main.py`: `create_app()` factory, `GET /health`,
    Gradio UI mounted at `/`. All API routes are registered before the Gradio mount.
  - `service.py`: `LocalTranslationService.from_env()`, the real engines from `MODELS_DIR` (default `./models`,
    written by `scripts/export_models.py`), CPU, fp32, one lock around inference.
  - `segmenter.py`: one sentence per segment, lines/list markers kept, PDF line joins, long-sentence split.
  - `engines.py`: adapters (token length, checked translation). `api.py`: `/v1/engines`, `/v1/translate`,
    errors `{code, message}` that never contain user text.
- Run with the fake (no model): `APP_FAKE_ENGINE=1 uv run uvicorn --factory offline_translator.app.main:create_app --port 7860`.
- Run with the real models: `uv run uvicorn --factory offline_translator.app.main:create_app --port 7860`.
- Dependencies: group `serve` (default group); Linux installs CPU-only PyTorch from the `pytorch-cpu` index.
- Offline: no CDN, no Google Fonts, no analytics (FastAPI docs/redoc off, system fonts, analytics disabled).

### File ownership
| Owner | Files |
|---|---|
| Baran | `app/contract.py`, `app/fake.py`, `app/main.py`, `app/service.py`, `app/api.py`, `app/engines.py`, `app/__init__.py`, `scripts/export_models.py`, `scripts/benchmark_latency.py`, `release/adapter/`, `tests/test_app_contract.py`, `pyproject.toml`, `uv.lock`, `.gitignore`, `CLAUDE.md` |
| Vuslat | `app/ui.py`, `app/examples.py`, `tests/test_ui.py` |
| Hugo | `Dockerfile`, `.dockerignore`, `scripts/docker/`, `README.md`, `release/licences/` |

(`app/` = `src/offline_translator/app/`.) Files not listed belong to Baran.
**Never edit a file owned by someone other than the user of this session.** Write the needed change as a request
under DECISIONS NEEDED FROM ME in the COMPACT REPORT instead.

## Workflow
- Work in the stages agreed with the user; stop after each stage, show the diff and wait for approval.
- Run `uv run pytest` before handing a stage over (the user commits).
- At the end of every stage, after the detailed explanation, add a block titled **COMPACT REPORT** in ONE code block,
  at most 17 lines, so the user can copy it as it is. Fixed lines, facts only, no explanations,
  no numbers the user did not ask for:
  ```
  STAGE: letter, base commit (HEAD before the stage; the user commits)
  CHANGED: files, new or modified
  TESTS: N passed, M failed, K skipped (and why), the command
  MODEL LOADED BY CLAUDE: no (anything run that loads a model; must always be "no")
  M1 BEHAVIOUR: unchanged, or what changed
  DEVIATIONS FROM SPEC: none, or list
  DECISIONS NEEDED FROM ME: none, or questions
  COMMANDS FOR ME TO RUN: exact commands, or none
  WHAT I SHOULD CHECK: at most 3 points
  RISKS: at most 3 points
  COMMIT: git add <exact files>
  COMMIT MESSAGE: git commit -m "<one line, imperative>"
  ```
