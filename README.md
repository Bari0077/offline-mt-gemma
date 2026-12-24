# Offline translator for confidential text

An offline translator for English↔Spanish and English↔French, so sensitive text (medical, legal, HR) never leaves your laptop. One model, Gemma 3 270M with a LoRA adapter, handles all four directions. OPUS-MT Marian is available as a second engine for comparison. Output is a machine draft and must be reviewed before use.

Master's course "Software Engineering for Deep Learning" (UPM), Group 9: Baran Dello, Vuslat Yagmur, Hugo Åslund.

## Run it (Docker)

```bash
docker pull ghcr.io/hugoaslund/offline-translator:m3
docker run --rm --name translator -p 127.0.0.1:7860:7860 ghcr.io/hugoaslund/offline-translator:m3
```

Open http://127.0.0.1:7860. The first pull needs internet; after that it works offline. The REST API is `POST /v1/translate` (request format in `src/offline_translator/app/contract.py`); `GET /health` and `GET /v1/engines` are also available.

To rebuild the image from source, first create the `models/` folder with `scripts/export_models.py` (usage is in the docstring at the top of the script). It reads the Gemma and OPUS-MT models from the local Hugging Face cache and the final LoRA adapter. The `Dockerfile` (two stages, CPU-only, locked dependencies) then copies that folder into the image. The model files are not in this repository.

## Repository contents

**Application (Milestone 3)** – `src/offline_translator/app/`
- `main.py` – creates the FastAPI app and mounts the web interface
- `api.py` – REST endpoints
- `contract.py` – supported directions, input limit, error codes, service interface
- `service.py` – sentence splitting, length checks, calls the selected engine
- `segmenter.py` – sentence segmenter
- `engines.py` – Gemma + LoRA and OPUS-MT Marian engines
- `ui.py`, `examples.py` – Gradio interface and example texts
- `fake.py` – fake service for tests

**Training and evaluation (Milestones 1 and 2)** – `src/offline_translator/`
- `data.py`, `training.py`, `evaluation.py`, `devtest_eval.py` – data loading, LoRA fine-tuning, FLORES+ evaluation
- `doe.py`, `doe_child.py`, `runner.py`, `final.py` – designed experiment and final training runs
- `analysis/` – statistical analysis of the experiment
- `model_export.py`, `benchmark.py` – model export and latency benchmark

**Scripts** – `scripts/`
- Data: `prepare_data.py`, `make_subset.py`, `make_final_subsets.py`
- Experiment: `make_design.py`, `run_doe.py`, `analyze_doe.py`, `run_final.py`
- Evaluation: `eval_baselines.py`, `eval_devtest.py`, `run_eval.py`
- Other: `train.py`, `merge.py`, `translate.py`, `export_models.py`, `benchmark_latency.py`, `docker/build_images.sh`

**Other folders**
- `tests/` – automated tests (pytest), mostly with fake engines and mocked data; `tests/m1_reference/` holds frozen copies of the Milestone 1 scripts
- `configs/` – settings for the experiment (`doe.yaml`) and the final runs (`final.yaml`)
- `release/adapter/` – the final LoRA adapter and its notice
- `results/` – baselines, devtest scores, experiment design, results and figures, learning curve
- `docs/M2_PLAN.md` – plan of the experiments
- `Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock` – container build and locked dependencies

## Data

The datasets are public and are not stored in this repository. Training uses OPUS-100 (en-es and en-fr), which `scripts/prepare_data.py` downloads from Hugging Face, cleans and turns into a four-direction training set. Evaluation uses FLORES+ (loaded from Hugging Face); only `scripts/eval_devtest.py` may load the devtest split.

## Reproducing the experiments

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed. In order: `prepare_data.py`, `make_subset.py`, `make_design.py`, `run_doe.py`, `analyze_doe.py`, `make_final_subsets.py`, `run_final.py`, `eval_devtest.py`. Each script's usage is in its docstring. Run the tests with `uv run pytest`.

## Results

On FLORES+ devtest, the fine-tuned model reaches a mean chrF++ of 49.29, against 33.84 for zero-shot Gemma 3 270M.

## Licences

Gemma is provided under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). The OPUS-MT Marian models are published under Apache-2.0.