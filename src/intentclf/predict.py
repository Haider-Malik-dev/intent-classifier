from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intentclf.config import require_model_dir
from intentclf.data import load_label_map


@dataclass(frozen=True)
class IntentScore:
    intent: str
    score: float


class IntentPredictor:
    """Loads a fine-tuned model directory once and scores texts against its intents."""

    def __init__(self, model_dir: str | Path, device: str = "cpu") -> None:
        # Transformers takes a path that is not a folder for a Hub name and goes online for it.
        self.model_dir = require_model_dir(model_dir)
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

    @torch.inference_mode()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        chunks = []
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

    def predict(self, texts: list[str], top_k: int = 3) -> list[list[IntentScore]]:
        top_k = max(1, min(top_k, len(self.labels)))
        probs = self.predict_proba(texts)
        results = []
        for row in probs:
            best = np.argsort(row)[::-1][:top_k]
            results.append([IntentScore(self.labels[i], float(row[i])) for i in best])
        return results
