import argparse
from collections.abc import Sequence
from pathlib import Path

from review_intel import __version__
from review_intel.config import Settings, load_settings
from review_intel.logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-intel",
        description="Multimodal customer review intelligence toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", type=Path, help="Path to a YAML configuration file")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO)")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="Analyze a CSV, JSON or JSONL file of reviews")
    analyze.add_argument("input", type=Path, help="Reviews file")
    analyze.add_argument(
        "-o", "--output", type=Path, default=Path("outputs/report.json"), help="Report path"
    )

    train = commands.add_parser(
        "train-authenticity", help="Train the multimodal authenticity classification head"
    )
    train.add_argument("dataset", type=Path, help="Labelled reviews file with a 'label' column")
    train.add_argument(
        "-o", "--output", type=Path, default=Path("artifacts/authenticity_head.pt")
    )
    train.add_argument("--epochs", type=int, default=15)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--validation-split", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    return parser


def run_analysis(input_path: Path, output_path: Path, settings: Settings) -> int:
    from review_intel.data_io import load_reviews, write_report
    from review_intel.factory import build_pipeline

    reviews = load_reviews(input_path)
    report = build_pipeline(settings).run(reviews)
    target = write_report(report, output_path)
    summary = report.summary
    print(f"Reviews analyzed : {summary.total_reviews}")
    print(f"Genuine          : {summary.genuine}")
    print(f"Fake             : {summary.fake}")
    print(f"AI-generated     : {summary.ai_generated}")
    print(f"Advertisements   : {len(report.advertisements)}")
    print(f"Complaint issues : {len(report.complaints)}")
    for issue in report.complaints[:5]:
        print(
            f"  [{issue.priority.value.upper():8}] {issue.product_id} / {issue.aspect}"
            f" - {issue.grievance_count} grievances, severity {issue.severity_score:.2f}"
        )
    print(f"Report written to {target}")
    return 0


def run_training(args: argparse.Namespace, settings: Settings) -> int:
    from review_intel.factory import build_feature_stack
    from review_intel.training.authenticity import (
        TrainingConfig,
        encode_reviews,
        load_labelled_reviews,
        train_authenticity_head,
    )

    reviews, labels = load_labelled_reviews(args.dataset)
    stack = build_feature_stack(settings)
    vectors = encode_reviews(stack, reviews)
    result = train_authenticity_head(
        vectors,
        labels,
        stack.layout,
        args.output,
        TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_split=args.validation_split,
            seed=args.seed,
            device=settings.models.device,
        ),
    )
    print(f"Best epoch          : {result.best_epoch}")
    print(f"Validation accuracy : {result.validation_accuracy:.4f}")
    print(f"Validation macro F1 : {result.validation_macro_f1:.4f}")
    print(f"Checkpoint saved to {result.checkpoint}")
    print("Set models.authenticity_head in your config to use it.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    settings = load_settings(args.config)
    if args.command == "analyze":
        return run_analysis(args.input, args.output, settings)
    return run_training(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
