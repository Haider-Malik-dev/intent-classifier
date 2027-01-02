# intent-classifier

Classifies banking customer-support messages into one of 77 intents
(`card_arrival`, `lost_or_stolen_card`, `exchange_rate`, ...), using the
[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) dataset. Three TF-IDF
models and a small BERT-Tiny fine-tune are trained on exactly the same split, so they can
be compared like for like. The one that scored best on validation, word and character
TF-IDF with logistic regression, is the selected model and gets 90.9% of the test
messages right. Messages it is unsure about can be handed to a person using a confidence
threshold chosen on the validation split.

The selected model can be saved together with its threshold, then used from the command line
or served with FastAPI. BERT-Tiny can be served the same way. There is also a config for
fine-tuning DistilBERT. It is best run on a GPU and has not been trained yet.

## Pipeline

```mermaid
flowchart LR
    A[BANKING77 train<br/>10,003 texts] -->|stratified 90/10, seed 42| B[train split]
    A --> C[validation split]
    T[BANKING77 test<br/>3,080 texts] --> E
    B --> D1[BERT-Tiny fine-tune<br/>HF Trainer]
    C -->|early stopping on macro-F1| D1
    B --> D2[TF-IDF baselines:<br/>LogReg, word+char LogReg, SVM]
    C -->|pick regularisation| D2
    C -->|pick rejection threshold| E
    D1 --> E[evaluate: metrics.json, report.md,<br/>confused_pairs.md, confusion_matrix.png]
    D2 --> E
    D1 --> F[predict, FastAPI /predict]
    D2 -->|LogReg only, saved with its threshold| F
```

The test set is only read when producing final numbers. Early stopping, checkpoint
selection, the baselines' regularisation strength, the choice of model and the
rejection threshold are all decided on the validation split.

## Quickstart

Python 3.12+. Install the CPU build of PyTorch first so pip does not pull the CUDA
wheels, then the package:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

pytest                               # 131 tests, no downloads, a few seconds
ruff check . && ruff format --check .
```

Everything goes through one command, `intentclf`:

```bash
intentclf baseline --config configs/distilbert.yaml      # TF-IDF baseline -> reports/baseline/
intentclf baseline --model tfidf-wordchar-svm            # -> reports/tfidf-wordchar-svm/
intentclf baseline --model tfidf-wordchar-logreg --save-dir models/tfidf-wordchar-logreg
intentclf predict --model-dir models/tfidf-wordchar-logreg "I still haven't received my card"
intentclf train --config configs/smoke.yaml              # BERT-Tiny, 1 epoch, 2k examples
intentclf evaluate --model-dir models/smoke-bert-tiny --out reports/smoke-bert-tiny
intentclf predict --model-dir models/smoke-bert-tiny "I still haven't received my card"
```

`predict` also takes a whole list. `--file` reads one message per line (`-` for stdin) from text
in UTF-8, or in the UTF-16 that `>` writes in Windows PowerShell. `--json` prints one object per
message with the same fields as the API below, plus the text:

```bash
intentclf predict --model-dir models/tfidf-wordchar-logreg --file inbox.txt --json > intents.jsonl
```

The first run downloads the dataset (about 1 MB) and the model weights into the
Hugging Face cache.

## Training

```bash
intentclf train --config configs/distilbert.yaml
intentclf evaluate --model-dir models/distilbert-banking77 --out reports/distilbert

intentclf train --config configs/bert-tiny.yaml          # about 12 minutes on the laptop CPU
intentclf evaluate --model-dir models/bert-tiny-banking77 --out reports/bert-tiny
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
the 15 most confused intent pairs, a low-confidence rejection table, scores against
accuracy), `report.md` (the same as tables), `confused_pairs.md` (the 10 intent pairs mixed
up most, counting both directions, with example test messages) and a row-normalised
`confusion_matrix.png`.
Without `--out`, `evaluate` writes to `reports/<model>`, for example `reports/bert-tiny`
for `models/bert-tiny-banking77`. It rebuilds the validation split from the model's
`train_summary.json` to pick the rejection thresholds; without that file it skips the
rejection table. It scores a saved TF-IDF folder in the same way.

**Hardware note.** The full DistilBERT run needs a GPU to be practical. I timed 28
DistilBERT training steps (batch 32, max length 64) on the laptop used for this repo
(Intel Core i5-4300M, 2 cores / 4 threads, 12 GB RAM, PyTorch 2.16 CPU, other jobs
running at the same time, so treat these as rough). A step took about 0.6 s plus
0.12 s per padded token. That works out to about 29 minutes per epoch with random
batches and about 12.5 minutes per epoch with the length-grouped batches the trainer
uses, so roughly 40 minutes for 3 epochs plus validation. I have not run it on this
machine. BERT-Tiny (4.4M parameters against DistilBERT's 66M) is small enough: its full
run took 712.2 s of training for 20 epochs on the same laptop. On Colab or any CUDA
machine:

```bash
git clone <this repo> && cd intent-classifier
pip install -e .            # Colab already ships a CUDA build of torch
intentclf train --config configs/distilbert.yaml
intentclf evaluate --model-dir models/distilbert-banking77 --out reports/distilbert
```

## Serving

```bash
intentclf serve --model-dir models/tfidf-wordchar-logreg --port 8000

curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "I still have not received my new card", "top_k": 3}'
```

`POST /predict` takes `{"text": str, "top_k": int = 3}` (text 1-1000 characters after
stripping whitespace, `top_k` 1-20) and returns
`{"intents": [{"intent": str, "score": float}, ...], "needs_person": bool | null}`, highest
score first. `GET /health` returns the model directory name, the number of intents and the
threshold in use. The model is loaded once, at startup.

`needs_person` is true when the top score is below the threshold. `baseline --save-dir` stores
the one picked on validation for 95% accuracy with the model, and `predict` and `serve` use it.
A fine-tuned transformer has none of its own, so `needs_person` is null until you set one with
`--threshold` or `INTENTCLF_THRESHOLD`, which also replace a stored value. Take the number from
the rejection table that `evaluate` writes for the same model: 0.8665 for the BERT-Tiny run
below. Scores from different models are not on the same scale.

A saved TF-IDF folder holds `tfidf.json` (settings, n-grams, threshold), `tfidf.npz` (weights),
`labels.json` and `train_summary.json`. These are read as text and arrays and cannot run code
when opened, as a joblib or pickle file can. That does not make a folder from somebody else
right, so run `evaluate` on it first. Serving one does not load PyTorch. The linear SVM cannot
be saved, because its scores are not between 0 and 1.

With Docker, the image holds code only and the trained model is mounted at runtime:

```bash
docker build -t intentclf .
docker run --rm -p 8000:8000 -v "$PWD/models/tfidf-wordchar-logreg:/model:ro" intentclf
```

## Results

Test set: the official BANKING77 test split, 3,080 utterances (40 per intent).
All runs on the i5-4300M laptop described above, CPU only, with other programs running,
so the times are rough.

| Model | Train data | Val macro-F1 | Test accuracy | Test macro-F1 | Time |
|---|---|---:|---:|---:|---|
| TF-IDF word 1-2 grams + logistic regression, alpha = 0.01 | 9,002 | 0.8815 | 0.8886 | 0.8889 | 128.8 s for 4 fits (alpha search) |
| TF-IDF word 1-2 + char 2-5 grams + logistic regression, alpha = 0.01 | 9,002 | 0.9007 | 0.9088 | 0.9089 | 213.6 s for 4 fits (alpha search) |
| TF-IDF word 1-2 + char 2-5 grams + linear SVM, C = 1 | 9,002 | 0.8954 | 0.9117 | 0.9118 | 41.4 s for 4 fits (C search) |
| BERT-Tiny (`configs/bert-tiny.yaml`) | 9,002, 20 epochs | 0.8997 | 0.9026 | 0.9025 | 712.2 s training |
| BERT-Tiny smoke run (`configs/smoke.yaml`) | 1,800, 1 epoch | 0.0796 | 0.1091 | 0.0844 | 5.8 s training |
| DistilBERT (`configs/distilbert.yaml`) | 9,002 | not run | not run | not run | see hardware note |

Each classical model's regularisation was picked on validation macro-F1:

- word n-grams + logistic regression: alpha = 1, 0.1, 0.01, 0.001 gave 0.8468, 0.8772,
  0.8815, 0.8718
- word + char n-grams + logistic regression: alpha = 1, 0.1, 0.01, 0.001 gave 0.8621,
  0.8929, 0.9007, 0.8961
- word + char n-grams + linear SVM: C = 0.01, 0.1, 1, 10 gave 0.8101, 0.8656, 0.8954,
  0.8932

BERT-Tiny ran all 20 epochs (early stopping with patience 3 never triggered) and kept
epoch 18, the best on validation macro-F1.

Adding character 2-5 grams to the word n-grams is the biggest gain: with logistic
regression, test errors drop from 343 to 281. The SVM on the same features does slightly
better on test (272 errors) and fits five times faster, but it is worse on validation
(0.8954 against 0.9007). Model choice follows validation everywhere in this repo, so the
word + char logistic regression is the one used for the rejection and error analysis
below. A gap of 9 test messages on a single split could go either way with another seed.

BERT-Tiny, fine-tuned on the full training split in about 12 minutes on this CPU, lands
between the word-only and word + char baselines (300 test errors). It is a 2-layer model,
not a stand-in for DistilBERT, which still needs a GPU run. The smoke run only proves
that train, evaluate, predict and serve work end to end.

The three TF-IDF rows come from a second run, which gave the same scores as the first. The
word-only fits have taken between 91 and 129 s on this laptop; the difference is load from
other programs, not the code. The selected model was also saved, loaded again and scored with
`intentclf evaluate --model-dir models/tfidf-wordchar-logreg`. Accuracy, macro-F1, every
per-intent score and the rejection table came out the same as before saving.

BANKING77 hardly repeats itself. Ignoring case and spacing, 6 of the 3,080 test messages and
1 of the 1,001 validation messages are also in the training split, so remembering them can add
at most 0.2 points to a test score. `baseline` prints both counts.

### Low-confidence rejection

A support team would let the model route the messages it is confident about and send
the rest to a person. For the selected model (word + char logistic regression),
confidence is the top softmax probability. For each target accuracy, the threshold is
the lowest confidence at which the validation messages kept reach that accuracy; the
test columns apply the same threshold unchanged. Coverage is the share of messages
routed automatically. From [`reports/tfidf-wordchar-logreg/report.md`](reports/tfidf-wordchar-logreg/report.md):

| Target accuracy (val) | Threshold | Val coverage | Val accuracy | Test coverage | Test accuracy |
|---|---:|---:|---:|---:|---:|
| none (keep all) | - | 1.000 | 0.899 | 1.000 | 0.909 |
| 0.90 | 0.131 | 0.999 | 0.900 | 1.000 | 0.909 |
| **0.95 (chosen)** | 0.578 | 0.907 | 0.950 | 0.910 | 0.953 |
| 0.97 | 0.776 | 0.827 | 0.971 | 0.839 | 0.973 |
| 0.99 | 0.974 | 0.590 | 0.992 | 0.587 | 0.992 |

At the chosen threshold of 0.578, 91.0% of test messages are routed automatically with
95.3% accuracy and the other 9.0% go to a person. The validation figures carried over to
test closely. Pushing from 95% to 99% accuracy costs about a third of the automatic
coverage. The 95% target is my assumption about what a support team would accept; the
other rows are there to pick a different trade-off. At the same 95% target the word-only
baseline keeps 86.2% of test messages at 94.9% accuracy, and BERT-Tiny keeps 88.8% at
95.1% (threshold 0.8665), so the better classifier also hands fewer messages to people.

This only measures uncertainty between the 77 known intents, since BANKING77 has no
messages about anything else. So I put texts from two other collections through the saved
model with `predict --file`. None of them should get an intent:

| Texts that are not for a bank | Number | Given an intent at 0.578 | at 0.776 | at 0.974 |
|---|---:|---:|---:|---:|
| Sentences from news and encyclopedias | 500 | 4.4% | 1.0% | 0.0% |
| Text messages about a parcel | 1,138 | 21.4% | 10.2% | 0.8% |
| Text messages about a phone plan | 1,287 | 7.1% | 2.6% | 0.3% |
| "Hi mum, I broke my phone" | 51 | 39.2% | 17.6% | 2.0% |

The threshold stops what is far from banking and misses what sounds like it. Most of the
parcel texts that got through went to `card_delivery_estimate` and `card_arrival`, or to
`edit_personal_details` when they asked for an address, and 17 of the 20 about a broken phone
to `lost_or_stolen_phone`. If such messages reach the same inbox, a threshold that only
aims at accuracy on banking messages is too low.

The sentences are the English development and test transcripts of
[FLEURS](https://huggingface.co/datasets/google/fleurs), and the messages come from a
[collection of reported scams](https://github.com/reportsmishing/Smishing-Dataset-IMC25), one
per wording. Both are CC BY 4.0.

### What a score is worth

For the selected model, a score can be read as the chance of being right, as long as the
message belongs to one of the 77 intents. Test messages by their top score:

| Top score | Messages | Mean score | Accuracy |
|---|---:|---:|---:|
| below 0.5 | 190 | 0.366 | 0.395 |
| 0.5 to 0.7 | 218 | 0.599 | 0.665 |
| 0.7 to 0.9 | 366 | 0.820 | 0.839 |
| 0.9 to 1.0 | 2,306 | 0.984 | 0.985 |

Over ten bands the average gap between score and accuracy, weighted by messages (expected
calibration error), is 0.010. For the word-only model it is 0.039: in all ten bands it is
right more often than it claims. The ten bands are in `report.md` of each model. BERT-Tiny was
scored before this was added, so it has no figure yet.

### Error analysis

The intent pairs the selected model confuses most on the test set, counting both
directions (from [`reports/tfidf-wordchar-logreg/confused_pairs.md`](reports/tfidf-wordchar-logreg/confused_pairs.md),
which also lists pairs 6-10 and three example messages per pair):

| Intent A | Intent B | A as B | B as A | Example (true -> predicted) |
|---|---|---:|---:|---|
| `top_up_failed` | `top_up_reverted` | 4 | 3 | "The app wouldn't accept my top up." (reverted -> failed) |
| `unable_to_verify_identity` | `why_verify_identity` | 3 | 3 | "I won't verify my identity." (why -> unable) |
| `verify_my_identity` | `why_verify_identity` | 4 | 2 | "Do I need to verify my identity?" (why -> verify) |
| `balance_not_updated_after_bank_transfer` | `transfer_not_received_by_recipient` | 4 | 1 | "I didn't get the money I transferred" (balance -> recipient) |
| `card_arrival` | `card_delivery_estimate` | 3 | 2 | "When will I get my card?" (arrival -> estimate) |

Two more pairs also have 5 errors: `virtual_card_not_working` predicted as
`get_disposable_virtual_card` (all 5 one way, for example "My disposable virtual card is
broken.") and `pending_top_up` predicted as `top_up_failed` (also all 5 one way).

All five are pairs whose names share most of their words and whose difference is one
detail: whether a top-up failed or was reversed, whether the customer cannot or will not
verify, whose account is missing the money, or arrival versus an estimate. N-gram
features see the shared words. Some of these errors are arguable rather than wrong:
"The app wouldn't accept my top up." is labelled `top_up_reverted`, and "how long do
money transfers take?" is labelled `transfer_not_received_by_recipient`, which reads
more like `transfer_timing`. The word-only baseline's top pairs are the same families
(identity verification, top-ups, transfers), with more errors in each of them.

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
- **One report writer for every model.** The baselines and the transformer go through the
  same `write_report`, so metrics, confusion matrices, confused-pair lists and rejection
  tables are directly comparable.
- **Character n-grams for the classical baselines.** Word n-grams treat "verify",
  "verified" and "verifying", or a typo, as unrelated features. Character 2-5 grams
  inside word boundaries share most of their features, which suits short, informal
  messages. The cost is a much larger feature space and slower logistic regression fits
  (213.6 s against 128.8 s for the four fits). `min_df=2` drops n-grams seen in only one
  training message.
- **Rejection threshold set for a target accuracy on validation.** Instead of calibrating
  the probabilities and picking a round number like 0.5, the threshold is the lowest
  confidence at which the kept validation messages reach the target accuracy. That only
  needs the confidence ranking to hold up on new data, and it works the same for the
  SVM's decision values. Accuracy is not monotonic in the threshold, so every cut is
  checked rather than stopping at the first that fails.
- **Confused pairs counted in both directions.** The directed list in `report.md` shows
  A -> B and B -> A separately. For error analysis the question is which two intents the
  model cannot tell apart, so `confused_pairs.md` adds them up and shows the messages.
- **Label map checked, not assumed.** Label ids are positions in the dataset's label list.
  The model saves `labels.json` and `id2label`; `evaluate` refuses to score a model whose
  label order differs from the dataset's, since that would silently produce near-zero
  accuracy.
- **TF-IDF models saved as JSON and npz, not joblib.** It takes more code than one
  `joblib.dump`, but opening the folder cannot run anything, and the n-grams and settings can
  be read. Loading rebuilds the scikit-learn pipeline, so the saved copy scores through the
  same code, and a test checks that the scores are identical before and after.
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
  are from a single seed and a single validation split; reporting mean and spread over
  3-5 seeds would be the next step. The gaps among the two word + char models and
  BERT-Tiny are 9 to 28 test messages, small enough that another seed could reorder them.
- No out-of-scope handling. Every message gets one of the 77 intents, and the low-confidence
  threshold lets a fifth of the messages about parcels through (see above). It was picked on
  banking messages only. Customers' own off-topic questions, as in CLINC150's out-of-scope
  split, were not tried; an explicit out-of-scope class may work better.
- The rejection threshold is picked on 1,001 validation messages, so it moves with the
  split. It held up on the test set here, but should be re-checked on real traffic, where
  messages are messier than BANKING77.
- Scores were compared with accuracy on BANKING77 messages only, and not yet for a fine-tuned
  transformer. Look at the table in `report.md` of a model before showing its scores to people.
- The API scores one text per request and has no auth or rate limiting. For CPU serving,
  exporting to ONNX and quantising would cut latency; batching concurrent requests would
  raise throughput.
- BANKING77 is short, clean, single-turn English from one bank. Longer messages, typos,
  multiple questions per message and other languages are not covered.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use and ethical considerations.

## Project layout

```
configs/            training configs (DistilBERT, BERT-Tiny full run, smoke run)
src/intentclf/
  config.py         dataclass + YAML loading
  data.py           dataset loading, stratified splits, label map, tokenisation
  train.py          fine-tuning with the HF Trainer and early stopping
  evaluate.py       test-set evaluation of a saved model
  baseline.py       TF-IDF baselines: word / word+char logistic regression, linear SVM
  tfidf.py          saves a TF-IDF model as JSON + npz and loads it again
  calibration.py    how closely the scores match the share of right answers
  rejection.py      confidence thresholds picked on validation, coverage vs accuracy
  metrics.py        accuracy, macro-F1, most-confused pairs
  report.py         metrics.json, report.md, confused_pairs.md, confusion matrix plot
  predict.py        opens either kind of model folder once, top-k intents
  api.py            FastAPI app
  cli.py            the `intentclf` command
reports/            evaluation outputs (committed)
tests/              pytest suite (tiny random BERT built on the fly)
```

## License

MIT. BANKING77 is released under CC BY 4.0 by PolyAI.
