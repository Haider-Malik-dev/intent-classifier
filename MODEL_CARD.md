# Model card: intentclf (BANKING77 intent classifier)

## Model

- Architecture: `distilbert-base-uncased` (66M parameters) with the standard
  sequence-classification head over 77 intents, fine-tuned end to end.
- Reference baseline: TF-IDF (word 1-2 grams, sublinear TF) + multinomial logistic regression.
- Code: this repository. Training config: `configs/distilbert.yaml`.

## Intended use

Routing English-language customer-support messages for a retail bank to one of 77
predefined intents (card issues, transfers, top-ups, exchange rates, identity checks,
...), for example to pick a help-centre article or a support queue. The output is a
ranked list of intents with softmax scores, meant to sit behind a confidence threshold
and a human fallback.

Not intended for:

- Automated decisions that affect a customer's account, money or access without human review.
- Messages outside banking support. The model has no "none of the above" class and will
  always return one of the 77 intents, often with high confidence.
- Languages other than English, or multi-turn conversations.

## Data

[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (Casanueva et al., 2020),
CC BY 4.0, pinned to Hub commit `1846984`.

- 10,003 training and 3,080 test utterances, 77 intents.
- The training set is imbalanced (35 to 187 examples per intent); the test set has
  exactly 40 per intent.
- Intent names are kept exactly as in the dataset, including the irregular
  `Refund_not_showing_up` and `reverted_card_payment?`.
- Validation: 10% of the training set, stratified by intent, seed 42. The test set is
  used only for the final numbers below.
- Utterances are short, single-sentence, written queries.

## Training setup

From `configs/distilbert.yaml`:

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Max sequence length | 64 tokens (28 of 9,002 training queries reach the cap) |
| Optimiser | AdamW (Trainer default), learning rate 5e-5, weight decay 0.01 |
| Schedule | linear decay, warmup over the first 10% of steps |
| Batch size | 32, dynamic padding, length-grouped batches |
| Epochs | up to 3, early stopping with patience 2 on validation macro-F1 |
| Checkpoint kept | best validation macro-F1 |
| Seed | 42 (data split and training) |

Estimated cost on the development laptop (Intel Core i5-4300M, CPU only): roughly 40
minutes for the full run, extrapolated from timed training steps. A GPU is recommended.
The code path was verified end to end with a 2-layer BERT-Tiny
(`google/bert_uncased_L-2_H-128_A-2`) on a 2,000-example subset for one epoch.

## Evaluation

**The DistilBERT configuration has not been trained yet, so there are no DistilBERT
metrics in this card.** Run `intentclf evaluate` after training and fill this section from
`reports/distilbert/metrics.json`.

Measured so far, on the full 3,080-utterance test set:

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| TF-IDF + logistic regression (reference baseline) | 0.8886 | 0.8889 |
| BERT-Tiny smoke run (1 epoch on 1,800 examples; pipeline check only) | 0.1091 | 0.0844 |

Metrics reported per run: accuracy, macro-F1, per-intent precision/recall/F1, a
row-normalised confusion matrix and the 15 most confused intent pairs (see `reports/`).
Macro-F1 is the primary metric because it weights all 77 intents equally.

## Limitations

- No out-of-scope detection. A message about the weather still gets a banking intent.
- Softmax scores are not calibrated. A score of 0.9 does not mean the model is right
  90% of the time; calibrate (e.g. temperature scaling on the validation split) before
  using a threshold.
- Several intents are close paraphrases of each other by definition (for example
  `card_arrival` vs `card_delivery_estimate`, or the pending/failed transfer and top-up
  intents). The confusion report in `reports/` lists the pairs that get mixed up most.
- Results come from a single seed.
- BANKING77 is clean, short, typed English. Real support traffic has longer messages,
  typos, code-switching and several questions in one message.

## Bias and ethical considerations

- The dataset reflects one bank's product set and customer base; intents and phrasing
  from other banks, regions or demographics are not represented.
- Errors are not equally costly. Misrouting `lost_or_stolen_card` or
  `compromised_card` delays a time-sensitive security action, while confusing two
  top-up intents is cheap. Per-class recall for security-related intents should be
  monitored separately and such messages should have a fallback route.
- The pretrained encoder carries biases from its web and book pre-training data. With
  77 narrow banking intents this is less visible than in open-ended generation, but
  it has not been measured here.
- Customer messages can contain personal data. The service does not log request bodies;
  any deployment that adds logging needs a retention and redaction policy.
