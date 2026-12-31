# Model card: intentclf (BANKING77 intent classifier)

## Model

- Selected model: TF-IDF (word 1-2 grams and character 2-5 grams, sublinear TF) +
  multinomial logistic regression over 77 intents. It has the best validation macro-F1 of
  the four models trained. `intentclf baseline --model tfidf-wordchar-logreg --save-dir
  <folder>` saves it with its rejection threshold as JSON and npz files, for `predict`,
  `serve` and `evaluate`.
- Also trained on the same split: the same model with word n-grams only; a linear SVM on
  the word + character features; and BERT-Tiny (`google/bert_uncased_L-2_H-128_A-2`, 4.4M
  parameters), fine-tuned end to end with `configs/bert-tiny.yaml`.
- Not trained yet: `distilbert-base-uncased` (66M parameters) with the standard
  sequence-classification head. The config is `configs/distilbert.yaml`.
- Code: this repository.

## Intended use

Routing English-language customer-support messages for a retail bank to one of 77
predefined intents (card issues, transfers, top-ups, exchange rates, identity checks,
...), for example to pick a help-centre article or a support queue. The output is a
ranked list of intents with softmax scores, meant to sit behind a confidence threshold
and a human fallback. The evaluation below shows how such a threshold behaves for the
best baseline.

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

For the DistilBERT run, which has not been done yet, from `configs/distilbert.yaml`:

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
minutes for the full run, extrapolated from timed training steps. For comparison, the
BERT-Tiny config (same settings except learning rate 5e-4, up to 20 epochs, patience 3)
took 712.2 s of training on that laptop. A GPU is recommended.
The code path was verified end to end with a 2-layer BERT-Tiny
(`google/bert_uncased_L-2_H-128_A-2`) on a 2,000-example subset for one epoch.

## Evaluation

**The DistilBERT configuration has not been trained yet, so there are no DistilBERT
metrics in this card.** Run `intentclf evaluate` after training and fill this section from
`reports/distilbert/metrics.json`.

Measured so far, on the full 3,080-utterance test set. Regularisation (and for BERT-Tiny,
the checkpoint) was chosen on validation macro-F1:

| Model | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| TF-IDF word n-grams + logistic regression | 0.8815 | 0.8886 | 0.8889 |
| TF-IDF word + char n-grams + logistic regression (best on validation) | 0.9007 | 0.9088 | 0.9089 |
| TF-IDF word + char n-grams + linear SVM | 0.8954 | 0.9117 | 0.9118 |
| BERT-Tiny, full training split, best of 20 epochs | 0.8997 | 0.9026 | 0.9025 |
| BERT-Tiny smoke run (1 epoch on 1,800 examples; pipeline check only) | 0.0796 | 0.1091 | 0.0844 |

Low-confidence rejection for the model that was best on validation (word + char logistic
regression): a threshold of 0.578 on the top probability, chosen on validation for 95%
accuracy on the messages kept, routed 91.0% of test messages automatically with 95.3%
accuracy and sent 9.0% to a person. Thresholds for 90%, 97% and 99% targets are in the
README and in `reports/tfidf-wordchar-logreg/report.md`. A model saved with `--save-dir` carries
the 95% threshold, and the API then sets `needs_person` on messages below it. A saved copy was
evaluated too and gave the same scores.

On the test set the scores of that model are close to the share of right answers: the expected
calibration error over ten bands is 0.010 (0.039 for the word-only model, not measured for
BERT-Tiny). 6 of the 3,080 test messages also occur in the training split.

Metrics reported per run: accuracy, macro-F1, per-intent precision/recall/F1, a
row-normalised confusion matrix, the 15 most confused intent pairs, the 10 most confused
pairs counting both directions with example messages (`confused_pairs.md`) and, where a
validation split is available, the rejection table (see `reports/`). Macro-F1 is the
primary metric because it weights all 77 intents equally.

## Limitations

- No out-of-scope detection. A message about the weather still gets a banking intent. The
  low-confidence threshold was tuned and tested on in-scope messages only; it is not
  evidence that off-topic messages would be caught.
- Scores match accuracy for the selected model on in-scope test messages only. For a message
  about something else, or for a fine-tuned transformer, a score of 0.9 may not mean 90%. Check
  the "Scores against accuracy" table of a model before showing its scores to people or
  comparing them across models.
- Several intents are close paraphrases of each other by definition (for example
  `card_arrival` vs `card_delivery_estimate`, or the pending/failed transfer and top-up
  intents). For the best baseline the most confused pairs are `top_up_failed` /
  `top_up_reverted` and the two identity-verification pairs involving
  `why_verify_identity`; `confused_pairs.md` in each report folder lists them with
  example messages.
- Results come from a single seed and a single validation split. The test-set gaps between
  the word + character baselines and BERT-Tiny are 9 to 28 messages, which another seed
  could reorder.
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
