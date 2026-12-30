"""Test helpers: a toy three-intent dataset and a tiny randomly initialised BERT.

build_tiny_model writes a one-layer BERT with a toy vocabulary to disk, so tests
exercise the real loading, tokenising, training and serving code without
downloading anything.
"""

from pathlib import Path

from intentclf.data import Split, label_maps, save_label_map

LABELS = ["card_arrival", "exchange_rate", "lost_or_stolen_card"]

_PHRASES = {
    "card_arrival": ["when will my card arrive", "card delivery is late", "card not arrived yet"],
    "exchange_rate": ["what is the exchange rate", "currency conversion rate", "rate for euros"],
    "lost_or_stolen_card": ["i lost my card", "my card was stolen", "someone took my card"],
}
_OPENERS = ["hi", "hello", "please help", "quick question", "urgent", "hey there", "excuse me"]
_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def make_split(labels: list[str] = LABELS) -> Split:
    texts, ids = [], []
    for label_id, label in enumerate(labels):
        for opener in _OPENERS:
            for phrase in _PHRASES[label]:
                texts.append(f"{opener} {phrase}")
                ids.append(label_id)
    return Split(texts, ids)


def _vocab() -> list[str]:
    words = {w for phrases in _PHRASES.values() for p in phrases for w in p.split()}
    words |= {w for opener in _OPENERS for w in opener.split()}
    return _SPECIAL_TOKENS + sorted(words)


def build_tiny_model(directory: Path, labels: list[str] = LABELS) -> Path:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    directory.mkdir(parents=True, exist_ok=True)
    vocab_file = directory / "vocab.txt"
    vocab_file.write_text("\n".join(_vocab()) + "\n", encoding="utf-8")

    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    tokenizer.model_max_length = 32
    id2label, label2id = label_maps(labels)
    config = BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    BertForSequenceClassification(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    save_label_map(labels, directory)
    return directory
