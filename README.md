# intent-classifier

Classifies banking customer-support messages into one of 77 intents
(`card_arrival`, `lost_or_stolen_card`, `exchange_rate`, ...). The main model is
`distilbert-base-uncased` fine-tuned on [BANKING77](https://huggingface.co/datasets/PolyAI/banking77).
A TF-IDF + logistic regression baseline is trained on exactly the same split, so the
two can be compared like for like. The trained model is served with FastAPI.

## Pipeline

```mermaid
flowchart LR
    A[BANKING77 train<br/>10,003 texts] -->|stratified 90/10, seed 42| B[train split]
    A --> C[validation split]
    T[BANKING77 test<br/>3,080 texts] --> E
    B --> D1[DistilBERT fine-tune<br/>HF Trainer]
    C -->|early stopping on macro-F1| D1
    B --> D2[TF-IDF + LogReg]
    C -->|pick regularisation| D2
    D1 --> E[evaluate: metrics.json,<br/>report.md, confusion_matrix.png]
    D2 --> E
    D1 --> F[FastAPI /predict]
```

The test set is only read when producing final numbers. Early stopping, checkpoint
selection and the baseline's regularisation strength are all decided on the validation
split.

## Quickstart

Python 3.12+. Install the CPU build of PyTorch first so pip does not pull the CUDA
wheels, then the package:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

pytest                               # 38 tests, no downloads, a few seconds
ruff check . && ruff format --check .
```

Everything goes through one command, `intentclf`:

```bash
intentclf baseline --config configs/distilbert.yaml      # TF-IDF baseline -> reports/baseline/
intentclf train --config configs/smoke.yaml              # BERT-Tiny, 1 epoch, 2k examples
intentclf evaluate --model-dir models/smoke-bert-tiny --out reports/smoke-bert-tiny
intentclf predict --model-dir models/smoke-bert-tiny "I still haven't received my card"
```

The first run downloads the dataset (about 1 MB) and the model weights into the
Hugging Face cache.

## Training

```bash
intentclf train --config configs/distilbert.yaml
intentclf evaluate --model-dir models/distilbert-banking77 --out reports/distilbert
```

The config is a YAML file loaded into a dataclass (`src/intentclf/config.py`). Unknown
keys are an error rather than silently ignored. Fields: `model_name`, `max_length`,
`learning_rate`, `epochs`, `batch_size`, `weight_decay`, `warmup_ratio`,
`early_stopping_patience`, `val_fraction`, `seed`, `output_dir`, and an optional
`subset_size` for quick runs.

A training run writes to `output_dir`:

- the best checkpoint by validation macro-F1 (`model.safetensors`, `config.json`, tokenizer files)
- `labels.json`: intent names in label-id order
- `train_summary.json`: config, validation scores, epochs completed, wall time, hardware

`evaluate` (and `baseline`) write `metrics.json` (accuracy, macro-F1, per-class scores,
the 15 most confused intent pairs), `report.md` (the same as tables) and a row-normalised
`confusion_matrix.png`.

**Hardware note.** The full DistilBERT run needs a GPU to be practical. I timed 28
DistilBERT training steps (batch 32, max length 64) on the laptop used for this repo
(Intel Core i5-4300M, 2 cores / 4 threads, 12 GB RAM, PyTorch 2.16 CPU, other jobs
running at the same time, so treat these as rough). A step took about 0.6 s plus
0.12 s per padded token. That works out to about 29 minutes per epoch with random
batches and about 12.5 minutes per epoch with the length-grouped batches the trainer
uses, so roughly 40 minutes for 3 epochs plus validation. I have not run it on this
machine. On Colab or any CUDA machine:

```bash
git clone <this repo> && cd intent-classifier
pip install -e .            # Colab already ships a CUDA build of torch
intentclf train --config configs/distilbert.yaml
intentclf evaluate --model-dir models/distilbert-banking77 --out reports/distilbert
```

## Serving

```bash
intentclf serve --model-dir models/distilbert-banking77 --port 8000

curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "I still have not received my new card", "top_k": 3}'
```

`POST /predict` takes `{"text": str, "top_k": int = 3}` (text 1-1000 characters after
stripping whitespace, `top_k` 1-20) and returns
`{"intents": [{"intent": str, "score": float}, ...]}`, highest score first. `GET /health`
returns the model directory name and the number of intents. The model is loaded once,
at startup.

With Docker, the image holds code only and the trained model is mounted at runtime:

```bash
docker build -t intentclf .
docker run --rm -p 8000:8000 -v "$PWD/models/distilbert-banking77:/model:ro" intentclf
```

## Results

Test set: the official BANKING77 test split, 3,080 utterances (40 per intent).
All runs on the i5-4300M laptop described above, CPU only.

| Model | Train data | Test accuracy | Test macro-F1 | Time |
|---|---|---:|---:|---|
| TF-IDF (1-2 grams) + logistic regression, alpha = 0.01 | 9,002 | 0.8886 | 0.8889 | 91 s for 4 fits (alpha search) |
| BERT-Tiny smoke run (`configs/smoke.yaml`) | 1,800, 1 epoch | 0.1091 | 0.0844 | 5 s training |
| DistilBERT (`configs/distilbert.yaml`) | 9,002 | not run | not run | see hardware note |

The baseline's regularisation was picked on validation macro-F1
(alpha = 1, 0.1, 0.01, 0.001 gave 0.8468, 0.8772, 0.8815, 0.8718). The smoke run only proves
that train, evaluate, predict and serve work end to end; its scores say nothing about
how well a properly trained transformer does.

The baseline's most frequent confusions are between intents that share vocabulary but
differ in meaning: `verify_my_identity` vs `why_verify_identity`, `top_up_failed` vs
`top_up_reverted` vs `pending_top_up`, and `balance_not_updated_after_bank_transfer` vs
`transfer_not_received_by_recipient`. Word overlap is what a bag-of-n-grams model relies
on, so these pairs are where a contextual encoder has the most room to help. Details are in
[`reports/baseline/report.md`](reports/baseline/report.md) and the
[confusion matrix](reports/baseline/confusion_matrix.png).

## Design decisions

- **Validation carved from train, stratified and seeded.** BANKING77 ships only train
  and test. Holding out 10% of train per intent gives every class validation examples
  (the smallest intent has 35 training examples) and keeps the test set out of every
  decision: early stopping, checkpoint choice and the baseline's regularisation.
- **Macro-F1 as the selection metric.** Training data ranges from 35 to 187 examples per
  intent. Accuracy can look fine while rare intents are ignored; macro-F1 weights every
  intent equally, which is closer to what a support team cares about. Accuracy is still
  reported.
- **Hugging Face `Trainer` rather than a hand-written loop.** Early stopping, best-checkpoint
  reload, LR warmup/decay and evaluation each epoch come built in. A custom loop would be
  more code to get wrong for a standard fine-tune. The cost is a heavier dependency and
  less visibility into the loop, and the API moves between major versions (for example
  `warmup_ratio` is gone in transformers 5).
- **Dynamic padding plus length-grouped batches.** Queries average 16 tokens, but a
  random batch of 32 nearly always contains one close to the 64-token cap, so most of the
  compute goes on padding. Padding per batch and grouping similar lengths cut the mean
  padded length from 46 to 17 tokens in my measurement. The trade-off is slightly less
  random batch composition.
- **Truncation length travels with the model.** `max_length` is written into the saved
  tokenizer (`model_max_length`), so the API truncates exactly as training did without a
  separate setting to keep in sync.
- **One report writer for both models.** The baseline and the transformer go through the
  same `write_report`, so metrics, confusion matrices and confused-pair lists are directly
  comparable.
- **Label map checked, not assumed.** Label ids are positions in the dataset's label list.
  The model saves `labels.json` and `id2label`; `evaluate` refuses to score a model whose
  label order differs from the dataset's, since that would silently produce near-zero
  accuracy.
- **Dataset revision pinned.** The loader pins a Hub commit of `PolyAI/banking77`, so a
  later change to the dataset repo cannot quietly change the numbers.
- **Serving.** The model loads once in FastAPI's lifespan handler, not per request.
  `/predict` is a plain `def`, so the CPU-bound forward pass runs in the threadpool
  instead of blocking the event loop. Weights are mounted into the container rather than
  baked into the image, which keeps the image independent of any particular training run.
- **Hermetic tests.** The tests build a one-layer random BERT with a toy vocabulary in a
  temp directory and use it to exercise training, prediction and the API. CI runs with
  `HF_HUB_OFFLINE=1`, so any accidental Hub access fails the build. One test that loads
  the real dataset is marked `network` and runs with `pytest -m network`.

## Limitations / next steps

- No DistilBERT numbers yet: the full run needs a GPU (see the hardware note). Results
  are from a single seed; reporting mean and spread over 3-5 seeds would be the next step.
- No out-of-scope handling. Every message gets one of the 77 intents. A production
  version needs a rejection threshold or an explicit out-of-scope class, tuned on data
  such as CLINC150's out-of-scope split.
- Scores are raw softmax outputs and are not calibrated. Temperature scaling on the
  validation split would make a confidence threshold meaningful.
- The API scores one text per request and has no auth or rate limiting. For CPU serving,
  exporting to ONNX and quantising would cut latency; batching concurrent requests would
  raise throughput.
- BANKING77 is short, clean, single-turn English from one bank. Longer messages, typos,
  multiple questions per message and other languages are not covered.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use and ethical considerations.

## Project layout

```
configs/            training configs (full run, smoke run)
src/intentclf/
  config.py         dataclass + YAML loading
  data.py           dataset loading, stratified splits, label map, tokenisation
  train.py          fine-tuning with the HF Trainer and early stopping
  evaluate.py       test-set evaluation of a saved model
  baseline.py       TF-IDF + logistic regression
  metrics.py        accuracy, macro-F1, most-confused pairs
  report.py         metrics.json, report.md, confusion matrix plot
  predict.py        IntentPredictor: load once, top-k intents
  api.py            FastAPI app
  cli.py            the `intentclf` command
reports/            evaluation outputs (committed)
tests/              pytest suite (tiny random BERT built on the fly)
```

## License

MIT. BANKING77 is released under CC BY 4.0 by PolyAI.
