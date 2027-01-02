import argparse
import codecs
import json
import logging
import sys
from pathlib import Path

from intentclf.config import (
    DEFAULT_MODEL_DIR,
    BadModelError,
    ConfigError,
    DatasetError,
    ModelNotFoundError,
    OutputError,
    TrainConfig,
    confidence_threshold,
    load_config,
)

# torch/transformers are imported inside the handlers so `intentclf --help` stays instant.
# Kept in sync with intentclf.baseline.BASELINES (a test checks this) for the same reason:
# importing scikit-learn just to build the parser would slow down every command.
BASELINE_NAMES = ("tfidf-logreg", "tfidf-wordchar-logreg", "tfidf-wordchar-svm")


def _train(args: argparse.Namespace) -> None:
    from intentclf.train import train

    summary = train(load_config(args.config))
    print(json.dumps(summary, indent=2))


def default_report_dir(model_dir: str) -> str:
    """One folder per model: models/bert-tiny-banking77 -> reports/bert-tiny."""
    return f"reports/{Path(model_dir).resolve().name.removesuffix('-banking77')}"


def _evaluate(args: argparse.Namespace) -> None:
    from intentclf.evaluate import evaluate_model

    out = args.out or default_report_dir(args.model_dir)
    metrics = evaluate_model(args.model_dir, out, batch_size=args.batch_size)
    print(f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {out}")


def _baseline(args: argparse.Namespace) -> None:
    from intentclf.baseline import BASELINES, run_baseline

    if args.save_dir and not BASELINES[args.model].has_probabilities:
        sys.exit(f"intentclf baseline: {args.model} has no scores between 0 and 1 to serve")
    config = load_config(args.config) if args.config else TrainConfig()
    out = args.out or BASELINES[args.model].report_dir
    metrics = run_baseline(config, out, kind=args.model, save_dir=args.save_dir)
    param = metrics["param"]
    print(
        f"{args.model} {param}={metrics[param]:g} val_macro_f1={metrics['val_macro_f1']:.4f} "
        f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"fit_time={metrics['fit_time_s']}s -> {out}"
    )
    repeats = [metrics[f"{part}_texts_also_in_train"] for part in ("val", "test")]
    print("messages also in the training split: {} validation, {} test".format(*repeats))
    if args.save_dir:
        print(f"model saved to {args.save_dir}")


def _messages(args: argparse.Namespace) -> list[str]:
    """The messages from the command line, or one per line from a file or stdin."""
    if bool(args.texts) == bool(args.file):
        sys.exit("intentclf predict: give either messages or --file")
    if args.texts:
        texts = args.texts
    else:
        try:
            raw = sys.stdin.buffer.read() if args.file == "-" else Path(args.file).read_bytes()
            # Excel and Notepad put an invisible mark in front of the first message. Behind the
            # other mark is UTF-16, which is what `>` writes in Windows PowerShell.
            marked = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
            texts = raw.decode("utf-16" if marked else "utf-8-sig").splitlines()
        except OSError as error:
            sys.exit(f"intentclf predict: cannot read {args.file}: {error.strerror}")
        except UnicodeDecodeError:
            sys.exit(f"intentclf predict: {args.file} is not UTF-8 or UTF-16 text")
    messages = [text.strip() for text in texts if text.strip()]
    if not messages:
        sys.exit("intentclf predict: there is no message to classify")
    return messages


def at_least_one(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def _predict(args: argparse.Namespace) -> None:
    from intentclf.predict import load_predictor, needs_person

    messages = _messages(args)
    predictor = load_predictor(args.model_dir)
    threshold = predictor.threshold if args.threshold is None else args.threshold
    handed_over = 0
    for text, scores in zip(messages, predictor.predict(messages, top_k=args.top_k), strict=True):
        flag = needs_person(scores, threshold)
        handed_over += bool(flag)
        if args.json:
            row = {"text": text, "intents": [vars(s) for s in scores], "needs_person": flag}
            print(json.dumps(row, ensure_ascii=False))
            continue
        print(text)
        for s in scores:
            print(f"  {s.score:.3f}  {s.intent}")
        if flag:
            print(f"  below {threshold:.3f}: send to a person")
    if args.file:
        count = "no threshold set" if threshold is None else f"{handed_over} for a person"
        print(f"{len(messages)} messages, {count}", file=sys.stderr)


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from intentclf.api import create_app
    from intentclf.predict import load_predictor

    # Loaded here and not at startup, where uvicorn would answer a bad folder with a traceback.
    predictor = load_predictor(args.model_dir)
    uvicorn.run(create_app(predictor, args.threshold), host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="intentclf", description="BANKING77 intent classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    threshold_help = (
        "flag messages whose top score is lower, for a person to handle "
        "(default: the value saved with the model, if any)"
    )

    p = sub.add_parser("train", help="fine-tune a transformer")
    p.add_argument("--config", required=True, help="YAML config, e.g. configs/distilbert.yaml")
    p.set_defaults(func=_train)

    p = sub.add_parser("evaluate", help="score a trained model on the test set")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--out", help="report directory (default: reports/<model>)")
    p.add_argument("--batch-size", type=int, default=64)
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("baseline", help="classical TF-IDF baselines")
    p.add_argument("--config", help="reuse seed / val_fraction / subset_size from a train config")
    p.add_argument(
        "--model",
        choices=BASELINE_NAMES,
        default=BASELINE_NAMES[0],
        help="which baseline to fit (default: %(default)s)",
    )
    p.add_argument("--out", help="report directory (default: reports/<model>, or reports/baseline)")
    p.add_argument("--save-dir", help="also save the model, for `predict`, `serve` and `evaluate`")
    p.set_defaults(func=_baseline)

    p = sub.add_parser("predict", help="top-k intents for one or more texts")
    p.add_argument("texts", nargs="*", help="messages, each one in quotes")
    p.add_argument("--file", help="read one message per line from this file, or - for stdin")
    p.add_argument("--json", action="store_true", help="print one JSON object per message")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--top-k", type=at_least_one, default=3, help="intents per message")
    p.add_argument("--threshold", type=confidence_threshold, help=threshold_help)
    p.set_defaults(func=_predict)

    p = sub.add_parser("serve", help="run the FastAPI service")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--threshold", type=confidence_threshold, help=threshold_help)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> None:
    # Windows gives a pipe the local code page, and `predict` prints the customer's message.
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("intentclf").setLevel(logging.INFO)
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ModelNotFoundError, BadModelError, ConfigError, DatasetError, OutputError) as error:
        sys.exit(f"intentclf {args.command}: {error}")


if __name__ == "__main__":
    main()
