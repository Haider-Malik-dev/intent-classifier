from dataclasses import dataclass
from pathlib import Path

import numpy as np

from intentclf.config import BadModelError, require_model_dir
from intentclf.data import load_label_map

# Marks a folder written by intentclf.tfidf. Any other folder is a fine-tuned transformer.
TFIDF_FILE = "tfidf.json"
TRANSFORMER_FILE = "config.json"


@dataclass(frozen=True)
class IntentScore:
    intent: str
    score: float


class Predictor:
    """A saved model that scores texts against its intents. Loaded once, then reused."""

    model_dir: Path
    labels: list[str]
    # Top scores below this go to a person. Only known if it was saved with the model.
    threshold: float | None = None

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        raise NotImplementedError

    def predict(self, texts: list[str], top_k: int = 3) -> list[list[IntentScore]]:
        top_k = max(1, min(top_k, len(self.labels)))
        probs = self.predict_proba(texts)
        results = []
        for row in probs:
            best = np.argsort(row)[::-1][:top_k]
            results.append([IntentScore(self.labels[i], float(row[i])) for i in best])
        return results


def load_predictor(model_dir: str | Path) -> Predictor:
    """Open a model folder with the class that wrote it."""
    folder = require_model_dir(model_dir)
    if (folder / TFIDF_FILE).exists():
        from intentclf.tfidf import TfidfPredictor as Saved
    elif (folder / TRANSFORMER_FILE).exists():
        Saved = IntentPredictor
    else:
        raise BadModelError(f"{folder} has neither {TFIDF_FILE} nor {TRANSFORMER_FILE} in it")
    try:
        return Saved(folder)
    except ImportError:  # PyTorch is not installed, which says nothing about the folder
        raise
    except Exception as error:  # a file that is missing or cut short can raise anything
        reason = " ".join(str(error).split())
        raise BadModelError(f"cannot use the model in {folder}: {reason}") from error


def needs_person(scores: list[IntentScore], threshold: float | None) -> bool | None:
    """Whether the best score is too low to act on. None when there is no threshold."""
    return None if threshold is None else scores[0].score < threshold


class IntentPredictor(Predictor):
    """Loads a fine-tuned transformer."""

    def __init__(self, model_dir: str | Path, device: str = "cpu") -> None:
        # Transformers takes a path that is not a folder for a Hub name and goes online for it.
        self.model_dir = require_model_dir(model_dir)

        # Imported here so that a saved TF-IDF model is served without loading PyTorch.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device)
        # The saved tokenizer carries model_max_length from training, so truncation
        # here matches what the model saw during fine-tuning.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device).eval()
        self.labels = load_label_map(self.model_dir)
        if len(self.labels) != self.model.config.num_labels:
            raise ValueError(
                f"{self.model_dir}: label map has {len(self.labels)} entries but the model "
                f"has {self.model.config.num_labels} outputs"
            )

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    texts[start : start + batch_size],
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**batch).logits
                chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
        if not chunks:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        return np.concatenate(chunks)
