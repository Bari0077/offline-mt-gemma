# M2 plan — implementation spec for Claude Code

Project: offline MT system, **Gemma 3 270M + LoRA** (`google/gemma-3-270m-it`), one model for
en→es, es→en, en→fr, fr→en. Milestone 2 = tune the model with a Design of Experiments (DoE).
Full rationale: `docs/SE4DL_M2_Plan.pdf` (local only, not in git). This file is the spec to implement;
where it differs from the PDF, this file wins (see "Decision log" at the end).

## Hard rules
- Use `uv` for everything (`uv run ...`, `uv add ...`). Lockfile is the source of truth.
- Hardware: MacBook Pro M3 Pro, PyTorch **MPS**, **fp32**.
- **Never read, load or evaluate FLORES+ devtest** unless the user explicitly asks. The DoE uses FLORES+ **dev** only.
- Never commit weights, `runs/`, `data/`, MLflow artifacts or per-sentence FLORES outputs (licence). Results CSVs and aggregate scores are fine.
- Names: "Gemma 3 270M + LoRA", "OPUS-MT Marian", "TranslateGemma 4B".
- Python: type hints, small modules, dataclasses for config, pytest tests for new logic.
- **Claude Code never starts training, evaluation, smoke tests or any other job that loads a model or takes
  more than a few minutes.** It may only run `uv run pytest` (tests never load real models) and quick checks.
  For anything else it prints the exact command and says what to look at afterwards; the user runs it in tmux.
- Do not change training/eval behaviour of the M1 scripts unless the spec says so.

## Experimental design
| Item | Value |
|---|---|
| Design | 3×3 factorial with blocks |
| Factor A: learning rate | `1e-4`, `3e-4`, `1e-3` (AdamW) |
| Factor B: effective batch | `16`, `32`, `64` = per-device 4 × grad accumulation `4`, `8`, `16` |
| Blocks | seeds `1,2,3,4,5` (block number = seed; each block contains all 9 combinations) |
| Runs | 45 independent runs (fresh LoRA adapter on the frozen base each time) |
| Run ID | `b{block}_lr{lr}_bs{effective_batch}`, e.g. `b3_lr3e-4_bs32` |
| Run order | blocks in order 1→5; order of the 9 runs randomised within each block, RNG seed `2026` |
| Seed controls | LoRA init, data shuffling, dropout (`transformers.set_seed(seed)`) |
| Response Y | mean of the 4 corpus chrF++ scores on full FLORES+ dev (997 sentences per direction) |
| Secondary | chrF++ per direction, BLEU per direction + mean, copy rate per direction + mean, final OPUS-100 val loss, sec/step, wall time |

## Fixed settings (contextual variables) — `configs/doe.yaml`
- Base model `google/gemma-3-270m-it` (log the revision hash).
- LoRA: r=16, alpha=32, dropout=0.05, target all linear layers (q,k,v,o,gate,up,down), embeddings frozen.
- Optimiser AdamW (library defaults for betas/eps/weight decay; log them), cosine schedule, **warm-up 10 % of the steps**
  (transformers 5.20 has no `warmup_ratio`; `warmup_steps=0.1` means `ceil(0.1 * total_steps)`, i.e. 100 / 50 / 25
  steps at batch 16 / 32 / 64 and 16,000 examples, 80 / 40 / 20 at the chosen 12,800; a test checks this on the
  real scheduler).
- 1 epoch over the fixed DoE training subset; max length 256; per-device batch 4.
- **No evaluation and no checkpoints during training**; validation loss computed once at the end on the
  M1 validation set `data/sft_full/validation` (1,000 cleaned OPUS-100 examples, 250 pairs per language pair
  × 2 directions). Secondary response only, never used for selection.
- Prompt (training = inference): `Translate the following text from {Source} to {Target}. Reply with the translation only.\n\n{text}` in Gemma's chat template; loss on the completion only.
- Decoding: greedy, `max_new_tokens=256` (M1 value), batched (batch 16, left padding).
- Metrics: sacreBLEU 2.6.0, chrF++ (`word_order=2`) and BLEU; store the signatures.
- **Copy rate** (M1's `run_eval.py` does not compute it): share of outputs whose normalised text equals the
  normalised source, with `normalize()` from M1 (NFC + whitespace collapsed). Per direction and mean over the
  4 directions. No chrF threshold.
- **FLORES+ loading (DoE code and `eval_baselines.py`)**: load only the dev files via `data_files=`
  (`dev/{code}.jsonl` at the pinned dataset revision M1 used; the files are jsonl, not parquet),
  so devtest is never downloaded, prepared or read. M1's `run_eval.py` keeps its behaviour unchanged.

## Training size (`pairs_per_lp` in `configs/doe.yaml`)
- **Chosen: `pairs_per_lp: 3200` → 4 × 3,200 = 12,800 examples** (each pair used in both directions; see the
  decision log after the smoke test). The smoke test ran at the earlier default `pairs_per_lp: 4000` (16,000).
- Candidate sizes (all divisible by 64): `12800, 16000, 19200, 25600, 32000` (`pairs_per_lp` 3200 … 8000).
- Chosen **once by the user** after the smoke test, then frozen for all 45 runs. Nothing is picked automatically.
  The smoke test prints, for every candidate size, the predicted time per run and the predicted total hours for
  45 runs: `t = sec_per_step / effective_batch` (slowest smoke run); `run_s = load_seconds + eval_seconds + t * n_examples`;
  `total_h = 45 * run_s / 3600`. `load_seconds` is **measured** in the smoke run (child process start until the first
  training step), not hard-coded.
- Smoke runs are **full-length**: the complete DoE subset at the current default size, lr `1e-3`, effective batch 16 and
  64, with full dev evaluation. They measure the real sustained speed (heat) and test for divergence.
- Rule: if the predicted run time at 16,000 is ≤ 50 min, use 16,000; otherwise use 12,800 (`pairs_per_lp: 3200`).

## Files to create
1. `src/offline_translator/` — move logic out of `scripts/train.py` and `scripts/run_eval.py`:
   `config.py` (frozen `RunConfig` dataclass: `run_id, lr, effective_batch, seed, block, n_train_examples`,
   properties `grad_accum`, `total_steps`), `data.py`, `training.py`, `evaluation.py`, `doe.py`.
   Old scripts become thin CLI wrappers with identical behaviour and defaults. DoE-only settings
   (warm-up ratio, no eval/checkpoints during training, per-device 4 × accumulation) are new options that
   only the DoE path switches on.
2. `scripts/make_subset.py` — build pairs from the en→X examples in `data/sft_full/train` (already cleaned and
   decontaminated in M1; use as is; **do not re-run M1 cleaning, never read FLORES**). Draw `pairs_per_lp` pairs
   for en-es and the same number for en-fr with seed 0, add the reversed direction, shuffle, save
   `data/doe_train.jsonl`, print sha256 (also write it to `results/doe/subset_sha256.txt`).
3. `scripts/make_design.py` — write `results/doe/design.csv`
   (`run_id, block, order_in_block, global_order, lr, effective_batch, grad_accum, seed`).
4. `scripts/run_doe.py` — the parent only orchestrates. Loop over `design.csv` in `global_order`; skip `run_id`s
   already in `results/doe/results.csv`. Each run is a **child process** (timeout `runner.timeout_min` in `configs/doe.yaml`, 120 min) that does
   train → val loss → full-dev eval (4 directions) → writes a metrics file → saves the adapter to
   `runs/doe/<run_id>/` (only after evaluation succeeded; every adapter is kept, gitignored).
   The parent appends the CSV row and the MLflow run (experiment `m2-doe`, tags: run_id, lr, batch, block,
   git_sha, package versions) **only if the child exited with code 0 and wrote its metrics file**.
   Otherwise: log it to `results/doe/failures.csv` and continue. At the end, retry failed runs up to 2 times;
   if any run is still missing, print a clear warning (the design needs all 45; never skip silently).
   Flags: `--smoke` (configs given on CLI, seed 99, full-length runs as above, writes `results/doe/smoke.csv`
   and prints the training-size table above), `--only RUN_ID`.
   **Note for stage D:** the runner uses the package's own dev-only FLORES+ loader
   (`offline_translator.data.load_flores_dev`: explicit `dev/{code}.jsonl` paths via `data_files=`, pinned revision,
   997 sentences checked). No module it uses may contain the string `devtest`, and nothing imports
   `scripts/run_eval.py` (which keeps M1's split-based loader).
5. `scripts/eval_baselines.py` — zero-shot Gemma and OPUS-MT Marian on full dev → `results/baselines/dev.csv`.
6. `scripts/make_fake_results.py` — synthetic `results.csv` with the real schema (for analysis development).
7. `scripts/analyze_doe.py` — outputs to `results/doe/report/` (PDF figures + booktabs `.tex` tables).
8. `scripts/run_final.py` (later) — train the chosen combination on a larger budget; compute fallback ratio
   `(G - Z) / (M - Z)` per direction on full dev (G = final model, Z = zero-shot, M = Marian).

`results/doe/results.csv` columns (stage D: `seed` and the timing/memory/divergence columns added):
`run_id, block, seed, global_order, lr, effective_batch, grad_accum, n_train_examples, total_steps,
chrf_en_es, chrf_es_en, chrf_en_fr, chrf_fr_en, chrf_mean, bleu_en_es, bleu_es_en, bleu_en_fr, bleu_fr_en, bleu_mean,
copy_rate_en_es, copy_rate_es_en, copy_rate_en_fr, copy_rate_fr_en, copy_rate_mean,
val_loss, sec_per_step, train_seconds, eval_seconds, val_seconds, load_seconds, peak_rss_mb, mps_driver_peak_mb,
swap_start_mb, swap_end_mb, diverged, attempt, started_at, finished_at, git_sha, status`
(`swap_start_mb`, `swap_end_mb` added after the smoke test; `results/doe/smoke.csv` has the stage-D columns.)

Superseded column list from before stage D:
`run_id, block, global_order, lr, effective_batch, grad_accum, n_train_examples, total_steps,
chrf_en_es, chrf_es_en, chrf_en_fr, chrf_fr_en, chrf_mean, bleu_en_es, bleu_es_en, bleu_en_fr, bleu_fr_en, bleu_mean,
copy_rate_en_es, copy_rate_es_en, copy_rate_en_fr, copy_rate_fr_en, copy_rate_mean,
val_loss, sec_per_step, train_seconds, eval_seconds, started_at, finished_at, git_sha, status`

## Internal validity
- Speed differences between runs come from memory pressure on an 18 GB machine (unified memory shared by MPS and
  the OS; swap in use). Training time (`train_seconds`, `sec_per_step`) is a **secondary** response only;
  chrF++ (Y) is not affected by speed: the computation is the same, only slower. `swap_start_mb` / `swap_end_mb`
  are logged per run as a covariate to explain slow runs. The experiment runs with the Mac left alone after a
  restart.

## Code freeze
- The experiment runs from git tag `m2-doe-v1`. If a bug is found after the tag: fix it, create a new tag
  (`m2-doe-v2`, …), and re-run **every** affected run. Never mix code versions inside one experiment
  (`git_sha` in `results.csv` must be the same for all 45 rows used in the analysis).

## Analysis spec (`analyze_doe.py`)
- Raw data table: 9 combinations × 5 seeds of `chrf_mean`.
- Descriptives: mean and SD per combination and per factor level.
- Figures: **one scatter plot per factor** (Y vs learning rate coloured by batch; Y vs batch coloured by LR; all runs,
  small jitter), **one box plot** of the 9 combinations; appendix: box plot per factor; interaction plot;
  normal probability plot of residuals; residuals vs fitted; residuals vs run order.
- GLM: `ols("chrf_mean ~ C(lr, Sum) * C(batch, Sum) + C(block, Sum)")`, `anova_lm(typ=3)`; overall model F-test.
- Levene test across the 9 combinations (`scipy.stats.levene`, report `center="mean"` and `"median"`).
- Tukey HSD on the 9 cell means if the interaction is significant, else on levels of significant factors.
  Uses the **GLM error variance** (MSE and error df from the model that includes blocks; 32 df) with the
  studentized range distribution — not `pairwise_tukeyhsd`, which ignores blocks.
- If assumptions fail: log transform, then HC3-robust ANOVA; note ART as alternative.
- Print the analysis configuration (formula, contrasts, α=0.05, Levene centre) so it can be screenshotted.

## Tests (pytest; tests never load real models)
- `grad_accum` and `total_steps` for all levels and sizes; size divisible by 64.
- Design: 45 rows; each combination exactly once per block; deterministic for RNG seed 2026; run-ID format.
- Prompt formatting identical for training and inference.
- chrF++ of identical strings = 100; copy-rate detection.
- Runner: rows already in `results.csv` are skipped; a failed child (non-zero exit, timeout or missing metrics
  file) goes to `failures.csv`, is retried up to 2 times, and produces a warning if still missing.
- No DoE module (and `eval_baselines.py`) contains the string `devtest`.
- Tukey: on data without blocks, our implementation matches `statsmodels` `pairwise_tukeyhsd`.
- Analysis runs end-to-end on fake results.

## Order of work
1. CLAUDE.md with the hard rules → 2. refactor + tests → 3. subset + design → 4. runner →
5. smoke test (lr 1e-3 at batch 16 and 64) + baselines, user runs overnight →
6. user chooses `pairs_per_lp` from the printed table, regenerate subset/design, `git tag m2-doe-v1`, user starts the DoE →
7. analysis script (develop on fake data) → 8. final model (optional) → 9. report tables/figures.

## Decision log (2026-11-29, before stage A)
- Subset built from `data/sft_full/train` (en→X examples + reversal), seed 0, equal pairs for en-es and en-fr; M1 cleaning not re-run, FLORES never read for it.
- Validation loss on the 1,000 M1 validation examples (`data/sft_full/validation`).
- Copy rate = normalised output equals normalised source; per direction + mean (M1 had no such function).
- One child process per run (90-min timeout; superseded: 120 min, see the log after the smoke test); results/MLflow written by the parent only on success; failed runs retried up to 2 times; warning if any of the 45 is missing.
- Every adapter kept in `runs/doe/<run_id>/`, saved only after evaluation succeeded.
- Tukey with the GLM error variance (blocks included), studentized range distribution.
- Fallback size 12,800 (`pairs_per_lp: 3200`) replaces 12,000; size chosen by the user from the smoke-test table.
- DoE code and `eval_baselines.py` load FLORES+ dev files only via `data_files=` (jsonl, see below).
- Run ID `b{block}_lr{lr}_bs{batch}`; block = seed.
- Warm-up 10 % as `warmup_steps=0.1` (no `warmup_ratio` in transformers 5.20).

## Decision log (2026-11-29, after stage A)
- Load time in the size table is measured in the smoke run (child start → first training step), not 180 s.
- Smoke runs are full-length (complete subset, lr 1e-3, batch 16 and 64, full dev evaluation).
- Warm-up checked by a test on the real scheduler: 100 / 50 / 25 steps for 1000 / 500 / 250 total steps.
- Bug after `m2-doe-v1`: fix, new tag, re-run every affected run; never mix code versions.
- FLORES+ dev files are jsonl at the pinned revision; `data_files=` points at `dev/{code}.jsonl`.

## Decision log (2026-11-29, after stage B)
- COMPACT REPORT: TESTS line gives skipped tests and why; a line states whether Claude ran anything that loads a model.
- Subset: pairs are sorted before sampling (independent of file order), sampled with `numpy.random.default_rng(0)`;
  `results/doe/subset_sha256.txt` is in `shasum -a 256 -c` format.
- `pairs_per_lp` must be a multiple of 16 (so 4 × pairs_per_lp is divisible by 64).

## Decision log (2026-11-29, stage D)
- Dev-only loader `load_flores_dev_set()`: files `dev/{eng,spa,fra}_Latn.jsonl`, 997 sentences each, identical ids.
- Child = `python -m offline_translator.doe_child <spec.json>`; per attempt `runs/<mode dir>/<run_id>/attempt<N>/`
  holds spec, child log, metrics.json and (local) hypotheses; the adapter goes to `runs/.../<run_id>/adapter/`
  only after evaluation succeeded. Dev evaluation reloads the base model with the saved adapter and merges it,
  exactly as M1 `run_eval.py --adapter` does.
- Divergence (valid result, never retried, `diverged=true`): any logged training loss or grad norm non-finite,
  non-finite validation loss, or a logged training loss > 3 x the first logged loss. Directions whose
  generation fails in a diverged run get chrF = 0, BLEU = 0, copy rate = NaN. Only crashes, timeouts and
  "exit 0 without metrics file" are failures.
- Timings: `load_seconds` = parent spawn -> first training step; `train_seconds` = first step -> end of training;
  `sec_per_step` = train_seconds / steps; `val_seconds` = validation loss; `eval_seconds` = dev evaluation incl.
  loading the merged model. Memory: `peak_rss_mb` (process) and `mps_driver_peak_mb` (sampled at each log).
- Size table: slowest smoke run's seconds per example; largest measured load and (val + eval) times.
- Modes: design → `results.csv`, `failures.csv`, MLflow `m2-doe`; `--smoke` → `smoke.csv`, `smoke_failures.csv`,
  `m2-doe-smoke`; `--dry-run` (20 steps, 100 validation examples, 50 dev sentences, logging every 5 steps,
  always starts fresh) → `dry_run.csv`, `dry_run_failures.csv`, `m2-doe-dry-run`.
- Pre-flight: subset sha256 must match `subset_sha256.txt` and the line count must match `pairs_per_lp`;
  design mode also requires `design.csv` = `make_design(configs/doe.yaml)`, no uncommitted changes in
  src/, scripts/, configs/ (unless `--allow-dirty`), and refuses to append to a results file from another git SHA.
- Baselines: `eval_baselines.py` → `results/baselines/dev.csv` (systems `gemma_zeroshot`, `opus_mt_marian`).

## Decision log (2026-11-29, after the smoke test)
- Commit hashes after the user's history rewrite: stage A `baf82ab`, B `af7f423`, C `a054739`, D `a3bf9c0`.
  Hashes in earlier chat reports are outdated; the M1 reference commit `9b6089d` is unchanged.
- Smoke test (git `a3bf9c0`, 16,000 examples, lr 1e-3, seed 99): no divergence at batch 16 or 64.
  Training 0.128 s per example at batch 16 and 0.222 s at batch 64; validation loss + dev evaluation about
  9–10 min per run; peak MPS memory 12.4 GB (batch 16) and 15.5 GB (batch 64).
- Training size: **12,800 examples (`pairs_per_lp: 3200`)** by the rule above (predicted run time at 16,000
  above 50 min). Subset and `subset_sha256.txt` regenerated; `design.csv` does not depend on the size.
- Batch-64 slowdown, diagnosis: the Mac has 18 GB RAM; the batch-64 smoke run peaked at 15.5 GB MPS memory,
  1.5 GB of swap was in use afterwards, and the machine was in use during the run. Time per step rose from about
  8–9 s to about 20 s between steps 25 and 241. Most likely memory pressure plus interactive use; the cause is not
  isolated. The experiment runs with the Mac left alone after a restart.
- Per-run timeout is `runner.timeout_min` in `configs/doe.yaml`, now **120 min** (was 90, hard-coded): a slow but
  valid batch-64 run must not be killed and retried. `run_doe.py --timeout-min` still overrides it.
- Swap in use (MB, from `sysctl -n vm.swapusage`) is recorded at the start of the child (before the model is
  loaded) and after dev evaluation: new columns `swap_start_mb`, `swap_end_mb` in `results.csv` and `metrics.json`
  (empty if it cannot be read). The new schema means an old `smoke.csv` cannot be appended to.

## Decision log (2026-12-02, stage F: final model / learning curve)
- Combination from the DoE analysis: lr `3e-4`, effective batch 16 (per-device 4 x accumulation 4); every other
  setting identical to the DoE (same child process `offline_translator.doe_child`, unchanged). Seed **1** for all
  sizes (same LoRA init; equals DoE block 1). Config: `configs/final.yaml`.
- Sizes 25,600 / 51,200 / 102,400 (1,600 / 3,200 / 6,400 steps; warm-up 160 / 320 / 640), run smallest first.
- Subsets (`scripts/make_final_subsets.py`, `offline_translator.final_subset`): drawn independently of the DoE
  subset (option a), from `data/sft_full/train` with the `subset.py` pair extraction (pairs present in both
  directions). `subset.py` itself has no FLORES step: FLORES+ decontamination (dev + the held-out split,
  English side, normalised exact match) was done in M1 and is inherited. Stage F re-applies it against FLORES+
  **dev** (dev files only; English side as in M1, plus the other-language side) and removes pairs overlapping
  the 1,000 M1 validation examples (either side, normalised); both counts per language pair go to
  `results/final/subset_filter_counts.csv`. Sampling: one `default_rng(0)` permutation of the sorted pool per
  language pair; blocks (first subset, then each increment) hold both directions and are shuffled separately,
  so each smaller file is a byte prefix of the next and every block is balanced. sha256 per file in
  `results/final/subset_sha256.txt` (`shasum -a 256 -c` format).
- Runner: the DoE parent (`runner.py`) per run with that run's file; results in `results/final/learning_curve.csv`
  (same columns as `results.csv`, block 0), failures in `results/final/failures.csv`, MLflow `m2-final`,
  adapters in `runs/final/<run_id>/adapter/`. Refuses uncommitted changes (no override), a subset sha256 or
  line-count mismatch, and rows from another git SHA. Timeout per run = max(120 min, 2 x estimate); estimate from
  the slowest DoE run at lr 3e-4 / batch 16. `--dry-run` only prints steps, warm-up, estimate and timeout.
- `--report` (compute only, no threshold, no fallback decision): `results/final/fallback.csv` with chrF++ of each
  final run, zero-shot Gemma and OPUS-MT Marian per direction and mean, and gap closed `(G - Z) / (M - Z)`
  (mean row from the mean chrF++ values; NaN if M = Z); figure `results/final/learning_curve.pdf`
  (chrf_mean vs training examples, log x; DoE point at 12,800 as seed-1 run `b1_lr3e-4_bs16` and the 5-seed
  mean ± sample SD).
- Devtest protocol. FLORES+ devtest is used for reporting only, never for decisions. Every choice (hyperparameters,
  data size, decoding, which adapter is the final model) is made on FLORES+ dev. The final model is the adapter with
  the highest dev chrF++ mean, a rule fixed before any devtest evaluation. Devtest is evaluated for the draft
  (102,400-example adapter, zero-shot Gemma, Marian) and once more for the final report (the adapter chosen by this
  rule). Both evaluations are reported. Every devtest evaluation is logged with date, git SHA and adapter hash.
## Decision log (2026-12-02, stage G: devtest evaluation)
- `src/offline_translator/devtest_eval.py` and `scripts/eval_devtest.py` are the only code allowed to contain the string
  `devtest` or load FLORES+ devtest (`tests/test_no_devtest.py` checks all of `src/` and `scripts/`; M1 `prepare_data.py`
  and `run_eval.py` are named legacy exceptions; only the script imports the module). CLAUDE.md has the same exception.
- Devtest: files `devtest/{eng,spa,fra}_Latn.jsonl` via `data_files=` at the pinned revision, **1,012 sentences per
  language**, identical ids, same `domain` per id in every language.
- CLI: `--system zeroshot | marian | adapter --adapter <path>`, `--confirm-test-set` required (without it nothing is
  loaded or logged), `--force`. Refuses (logged): uncommitted changes, missing adapter weights, a system key already
  evaluated successfully (zeroshot / marian / `adapter_<sha256 of adapter_model.safetensors>`) unless `--force`,
  and for an adapter: no successful zero-shot or Marian devtest run, or their outputs changed (sha256 in the log).
  A failed evaluation is logged as `failed` and does not block a repeat. Order: zeroshot, marian, adapter.
- Decoding as on dev: Gemma greedy, batch 16, `max_new_tokens` 256 (adapter merged as in the DoE child); Marian beam 4.
- Statistics: sacreBLEU 2.6.0, `SACREBLEU_SEED=12345`, 1,000 resamples. Per direction chrF++ / BLEU CIs from sacreBLEU
  `corpus_score(n_bootstrap=1000)` (checked against our resampling at run time); copy rate, the 4-direction mean and
  subgroups use the same resample indices (`default_rng(12345).choice(n, (1000, n))`), shared by all directions.
  CI = sacreBLEU `estimate_ci` (bootstrap mean, half-width) plus bounds. Paired bootstrap (adapter vs zero-shot and vs
  Marian, chrF++ and BLEU): sacreBLEU `PairedTest` per direction; same procedure on per-resample means for the mean.
- Adapter only: chrF++ (with CI) per FLORES+ domain and per length third. Thirds: cut points = numpy linear 1/3 and 2/3
  quantiles of the English devtest source lengths in characters; each sentence id gets one third for all directions
  (short <= q1 < medium <= q2 < long). Cut points and group sizes are logged.
- Output: `results/devtest/devtest_scores.csv` (long format, appended), `results/devtest/eval_log.csv` (one row per
  invocation with `--confirm-test-set`: date, git SHA, adapter hash, signatures, hyps sha256, baseline eval ids);
  per-sentence outputs in `results/devtest/hyps/<system_key>/<eval_id>/` (gitignored, never committed).
