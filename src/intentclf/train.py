import json
import logging
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from intentclf.config import TrainConfig, require_writable_dir
from intentclf.data import (
    Split,
    label_maps,
    load_banking77,
    save_label_map,
    tokenize_split,
    train_val_split,
)
from intentclf.metrics import trainer_metrics

logger = logging.getLogger(__name__)


def train(config: TrainConfig) -> dict[str, Any]:
    require_writable_dir(config.output_dir)
    data = load_banking77()
    train_split, val_split = train_val_split(
        data.train, config.val_fraction, config.seed, config.subset_size
    )
    logger.info(
        "train=%d val=%d labels=%d", len(train_split), len(val_split), len(data.label_names)
    )
    return fine_tune(config, train_split, val_split, data.label_names)


def fine_tune(
    config: TrainConfig, train_split: Split, val_split: Split, label_names: list[str]
) -> dict[str, Any]:
    """Fine-tune `config.model_name` and save the best checkpoint (by val macro-F1)."""
    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    id2label, label2id = label_maps(label_names)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.model_max_length = config.max_length
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, num_labels=len(label_names), id2label=id2label, label2id=label2id
    )

    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        weight_decay=config.weight_decay,
        # transformers 5 reads a float in [0, 1) here as a fraction of total steps.
        warmup_steps=config.warmup_ratio,
        # Queries average ~16 tokens but a random batch of 32 usually contains one near
        # max_length. Batching similar lengths together cuts the padded compute ~2-3x.
        train_sampling_strategy="group_by_length",
        dataloader_pin_memory=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        seed=config.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenize_split(train_split, tokenizer, config.max_length),
        eval_dataset=tokenize_split(val_split, tokenizer, config.max_length),
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=trainer_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)],
    )

    start = time.perf_counter()
    train_output = trainer.train()
    wall_time = time.perf_counter() - start
    val_metrics = trainer.evaluate()  # best checkpoint is loaded at this point

    trainer.save_model(str(output_dir))
    save_label_map(label_names, output_dir)
    # Intermediate checkpoints only exist for early stopping; the best one is now in output_dir.
    shutil.rmtree(checkpoint_dir, ignore_errors=True)

    summary = {
        "config": config.to_dict(),
        "train_examples": len(train_split),
        "val_examples": len(val_split),
        "epochs_completed": round(float(train_output.metrics.get("epoch", 0.0)), 2),
        "val_accuracy": val_metrics["eval_accuracy"],
        "val_macro_f1": val_metrics["eval_macro_f1"],
        "train_wall_time_s": round(wall_time, 1),
        "hardware": _hardware(),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _hardware() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    cpu = platform.processor() or platform.machine()
    return f"CPU: {cpu}, torch threads={torch.get_num_threads()}"
