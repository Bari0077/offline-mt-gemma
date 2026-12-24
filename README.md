# Offline translator for confidential text

An offline translator for English↔Spanish and English↔French, so sensitive text (medical, legal, HR) never leaves your laptop. One model, Gemma 3 270M with a LoRA adapter, handles all four directions. OPUS-MT Marian is available as a second engine for comparison. Output is a machine draft and must be reviewed before use.

Master's course "Software Engineering for Deep Learning" (UPM), Group 9: Baran Dello, Vuslat Yagmur, Hugo Åslund.

## Run it (Docker)

```bash
docker pull ghcr.io/hugoaslund/offline-translator:m3
docker run --rm --name translator -p 127.0.0.1:7860:7860 ghcr.io/hugoaslund/offline-translator:m3
```

Open http://127.0.0.1:7860. The first pull needs internet; after that it works offline. The REST API is `POST /v1/translate` (request format in `src/offline_translator/app/contract.py`).

To rebuild the image from source, first create the `models/` folder with `scripts/export_models.py` (usage is in the docstring at the top of the script). It reads the Gemma and OPUS-MT models from the local Hugging Face cache and the final LoRA adapter. The `Dockerfile` then copies that folder into the image.

## Repository

- `src/` – translation engines, service, API and web interface
- `tests/` – automated tests
- `scripts/` – model export, latency benchmark, Docker helper
- `release/` – LoRA adapter and notice
- `results/` – Milestone 2 experiment results
- `docs/`, `configs/` – plans and configuration
- `Dockerfile` – two-stage, CPU-only image with the models included

## Results

On FLORES+ devtest, the fine-tuned model reaches a mean chrF++ of 49.29, against 33.84 for zero-shot Gemma 3 270M.

## Licences

Gemma is provided under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). The OPUS-MT Marian models are published under Apache-2.0.